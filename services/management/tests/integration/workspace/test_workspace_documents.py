"""The agent reads the source documents and keeps what they say with checked quotes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call

from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import at_phase, read_names, turn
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
    content = csv_bytes(frame)

    async def build():
        up = await upload_dataset(
            client, w.s.session, w.s.project["id"], content=content, filename="bank.csv"
        )
        await read_names(client, w.s, up.json()["data"]["id"])
        body = {
            "dataset_version_id": up.json()["data"]["latest_version"]["id"],
            "outcome": "y",
            "positive": "yes",
        }
        answer = await client.post(f"{w.base}/checks", json=body, headers=w.s.headers)
        await job(harness, client, w.base, answer)

    await harness.remembered(client, ("checked", content), build)
    return w


async def upload(client, w, name: str, data: bytes):
    return await client.post(
        f"{w.base}/documents",
        files={"file": (name, data, "application/octet-stream")},
        headers=w.s.headers,
    )


async def test_the_agent_reads_the_bank_description_and_keeps_what_it_says(harness: Harness):
    async with harness.client() as client:
        frame = bank()
        longest = str(frame.duration.max())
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
                    {"columns": ["no_such_column"], "meaning": "Nothing", "role": "measure"},
                    {"columns": ["job"], "meaning": "Job", "rests_on": "source",
                     "evidence": [{"ref": "f" * 64, "quote": "job"}]},
                    # what nobody says is written down as the agent's own reading; the outcome's
                    # values are read through the gate only
                    {"columns": ["job"], "meaning": "Kind of work", "role": "measure",
                     "codes": [{"value": "services", "means": "nobody asked", "missing": True}]},
                    {"columns": ["y"], "meaning": "Subscribed", "codes": [
                        {"value": "no", "means": "not known", "missing": True}]},
                    {"columns": ["duration"], "meaning": "Length of the call",
                     "measured": "after_outcome", "reason": "known only after the call",
                     # the words tell of the column, and not that this value is unknown
                     "codes": [{"value": longest, "means": "never hung up", "missing": True}],
                     **says(DURATION)},
                ]}, call_id="describe")],
                # a passage that lists the values and not every one the column holds
                [function_call("data_describe_columns", {"items": [
                    {"columns": ["job"], "codes": [], **says('"services","student","technician"')},
                    {"columns": ["age"], "meaning": "Age in years"},
                ]}, call_id="listed")],
                # the contract is written by a call of its own when the findings are read, and
                # only once while nobody says more
                [function_call("data_findings", {}, call_id="first")],
                [function_call("write_contract", {"columns": [
                    {"column": "age", "low": 0, "high": 30, "why": "nobody is older"},
                    {"column": "pdays", "low": 0, "why": "a count of days",
                     "said_wrong": "nobody said this of it"},
                    {"column": "no_such_column", "low": 0, "why": "nothing"},
                    {"column": "y", "why": "yes or no", "written": "yes|no"},
                ]}, call_id="contract")],
                [assistant_message("written")],
                [function_call("data_findings", {}, call_id="second")],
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
        assert set(said["refused"]) == {"age", "no_such_column", "job"}
        assert "not in the document" in said["refused"]["age"]
        assert said["columns"]["pdays"]["sourced"] and said["columns"]["pdays"]["explains"]
        assert said["columns"]["duration"]["kept_as"] == "sourced"
        (word,) = said["columns"]["job"]["to_treat"]
        assert word["kind"] == "missing_word" and word["rows"]["services"] > 0
        listed = json.loads(sent(model, "listed"))["columns"]
        # what must hold is counted by code; what breaks it is a finding the assistant reads
        written = json.loads(sent(model, "contract"))
        assert written["written"] == 3 and set(written["refused"]) == {"no_such_column", "pdays"}
        assert "copy their words" in written["refused"]["pdays"]
        for call in ("first", "second"):
            shown = json.loads(sent(model, call))
            (old,) = [f for f in shown["findings"] if f["kind"] == "out_of_range"]
            assert old["columns"] == ["age"] and old["rows"] > 0
            assert "contract_not_written" not in shown
        listed = listed["job"]
        assert not listed["levels_read"]
        assert list(listed["not_in_the_quote"]["values"]) == ["admin."]
        assert "data_look_at_outcome" in said["columns"]["y"]["outcome"]
        assert said["columns"]["duration"]["sourced"]

        book = (await client.get(f"{w.base}/dictionary")).json()["data"]
        labels = {c["column"]: c["label"] for c in book["columns"]}
        assert labels == {"pdays": "sourced", "duration": "sourced", "age": "no source",
                          "job": "no source", "y": "no source"}  # fmt: skip
        (code,) = [e for e in book["extracts"] if e["kind"] == "code"]
        assert code["code"] == "999" and code["quote"] == PDAYS

        found = (await client.get(f"{w.base}/findings")).json()["data"]
        read = [f for f in found if f["kind"] == "missing_word"]
        (guess,) = [f for f in read if f["columns"] == ["duration"]]
        assert "assumed: " in guess["reason"] and not guess.get("documented")
        explained = [f for f in found if f.get("documented")]
        assert explained and all(f["columns"] == ["pdays"] for f in explained)

        context = (await client.get(f"{w.base}/context")).json()["data"]
        assert context["datasheet"]["sampling"] == "A random 10% (4119) of the full file"
        assert {"ref": sha, "quote": SAMPLE} in context["evidence"]

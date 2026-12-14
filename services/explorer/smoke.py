"""Smoke check, not a repo test: POST /explore against an in-process OpenAI-style mock gateway.

Run: python services/explorer/smoke.py  (in the explorer's own venv)
"""

import glob
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

LEASE = "fake-lease-not-a-real-key"
LOG: list[dict] = []
# what the fake model says (a blank line, doubled spaces) and what the service keeps of it
EXPLANATION_RAW = "Group b has the higher mean (4.0).\n\n-  Group a: 1.5\n- Group b: 4.0\n"
EXPLANATION = "Group b has the higher mean (4.0).\n- Group a: 1.5\n- Group b: 4.0"
CODE = """```json
{"input_tables": ["t"], "detailed_instruction": "mean v by g", "display_instruction": "mean **v** by **g**",
 "output_fields": ["g", "mean_v"], "chart": {"chart_type": "Bar Chart", "encodings": {"x": "g", "y": "mean_v"}, "config": {}},
 "field_metadata": {"g": "Category", "mean_v": "Number"}, "output_variable": "mean_by_g", "reason": "x"}
```
```python
import pandas as pd
import duckdb
df = pd.read_parquet("data/t.parquet")
mean_by_g = df.groupby("g", as_index=False)["v"].mean().rename(columns={"v": "mean_v"})
```"""
CODE_FOLLOWUP = (
    CODE.replace("mean v by g", "max v by g")
    .replace('["g", "mean_v"]', '["g", "max_v"]')
    .replace('"y": "mean_v"', '"y": "max_v"')
    .replace('"mean_v": "Number"', '"max_v": "Number"')
    .replace(
        'mean_by_g = df.groupby("g", as_index=False)["v"].mean().rename(columns={"v": "mean_v"})',
        'mean_by_g = df.groupby("g", as_index=False)["v"].max().rename(columns={"v": "max_v"})',
    )
)
CODE_TWO = CODE.replace('["t"]', '["t", "u"]').replace(
    'mean_by_g = df.groupby("g", as_index=False)["v"].mean().rename(columns={"v": "mean_v"})',
    'u = pd.read_parquet("data/u.parquet")\n'
    'mean_by_g = df.merge(u, on="g").groupby("g", as_index=False)["v"].mean()'
    '.rename(columns={"v": "mean_v"})',
)
USE_TWO = False


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last = body["messages"][-1]["content"]
        explain = body["messages"][0]["content"].startswith("You explain the result")
        followup = isinstance(last, str) and last.startswith("This is the result from the latest")
        LOG.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "followup": followup,
                "explain": explain,
                "explain_user": last if explain else "",
                "explain_system": body["messages"][0]["content"] if explain else "",
                "messages": len(body["messages"]),
            }
        )
        reply = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "m"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": EXPLANATION_RAW
                        if explain
                        else (CODE_FOLLOWUP if followup else CODE_TWO if USE_TWO else CODE),
                    },
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        out = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def main() -> int:
    global USE_TWO
    sandbox_tmp = tempfile.mkdtemp(prefix="smoke_tmp_")
    tempfile.tempdir = sandbox_tmp  # every temp dir the service makes lands here

    server = HTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fastapi.testclient import TestClient

    from app import app

    body = {
        "table": [
            {"g": "a", "v": 1},
            {"g": "a", "v": 2},
            {"g": "b", "v": 3},
            {"g": "b", "v": 5},
        ],
        "table_name": "t",
        "question": "mean of v by g",
        "gateway_base": f"http://127.0.0.1:{server.server_port}/explore",
        "lease": LEASE,
        "model": "lease-model",
    }
    res = TestClient(app).post("/explore", json=body).json()
    rows = {r["g"]: r["mean_v"] for r in res.get("rows", [])}
    dialog = res.get("dialog") or []
    # a follow-up on the first answer: its dialog and a sample of its rows go back in
    follow = (
        TestClient(app)
        .post(
            "/explore",
            json={
                **body,
                "question": "and the max instead?",
                "dialog": dialog,
                "data_sample": res.get("rows"),
            },
        )
        .json()
    )
    follow_rows = {r["g"]: r["max_v"] for r in follow.get("rows", [])}
    USE_TWO = True
    multi = (
        TestClient(app)
        .post(
            "/explore",
            json={
                **{k: v for k, v in body.items() if k not in ("table", "table_name")},
                "tables": [
                    {"name": "t", "table": body["table"]},
                    {"name": "u", "table": [{"g": "a"}, {"g": "b"}]},
                ],
            },
        )
        .json()
    )
    USE_TWO = False
    followed = [e for e in LOG if e["followup"] and not e["explain"]]
    explained = [e for e in LOG if e["explain"]]
    # the explanation call sees the question and result rows, never the source table's 4 rows
    saw_source = any('"v": 1' in e["explain_user"] for e in explained)
    leftover = glob.glob(os.path.join(sandbox_tmp, "explorer_*"))
    bearer = any(entry["auth"] == f"Bearer {LEASE}" for entry in LOG)

    print("status", res.get("status"))
    print("explanation", repr(res.get("explanation")), "follow-up", repr(follow.get("explanation")))
    print("explain calls", len(explained), "source rows sent to it", saw_source)
    print("message", res.get("message"))
    print("code", repr(res.get("code")))
    print("rows", res.get("rows"))
    print("row_count", res.get("row_count"), "columns", res.get("columns"))
    print("chart", res.get("chart"))
    print("df_version", res.get("df_version"), "dialog_digest", res.get("dialog_digest"))
    print("gateway calls", len(LOG), "bearer lease seen", bearer)
    print(
        "dialog messages",
        len(dialog),
        "follow-up status",
        follow.get("status"),
        follow.get("message"),
    )
    print("follow-up rows", follow.get("rows"), "dialog now", len(follow.get("dialog") or []))
    print("gateway saw follow-up messages", [e["messages"] for e in followed])
    print("temp dirs left", leftover)

    ok = (
        res.get("status") == "ok"
        and res.get("code")
        and rows == {"a": 1.5, "b": 4.0}
        and bearer
        and len(dialog) >= 3
        and follow.get("status") == "ok"
        and follow_rows == {"a": 2, "b": 5}
        and len(follow.get("dialog") or []) == len(dialog) + 2
        and len(followed) == 1
        and res.get("explanation") == EXPLANATION
        and follow.get("explanation") == EXPLANATION
        and len(explained) == 3
        and multi.get("status") == "ok"
        and {r["g"]: r["mean_v"] for r in multi.get("rows", [])} == rows
        and not saw_source
        and all(
            "Markdown" in e["explain_system"] and "ONE lead sentence" in e["explain_system"]
            for e in explained
        )
        and not leftover
    )
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

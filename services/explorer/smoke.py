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


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        LOG.append({"path": self.path, "auth": self.headers.get("Authorization")})
        reply = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", "m"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": CODE},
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
    leftover = glob.glob(os.path.join(sandbox_tmp, "explorer_*"))
    bearer = any(entry["auth"] == f"Bearer {LEASE}" for entry in LOG)

    print("status", res.get("status"))
    print("message", res.get("message"))
    print("code", repr(res.get("code")))
    print("rows", res.get("rows"))
    print("row_count", res.get("row_count"), "columns", res.get("columns"))
    print("chart", res.get("chart"))
    print("df_version", res.get("df_version"), "dialog_digest", res.get("dialog_digest"))
    print("gateway calls", len(LOG), "bearer lease seen", bearer)
    print("temp dirs left", leftover)

    ok = (
        res.get("status") == "ok"
        and res.get("code")
        and rows == {"a": 1.5, "b": 4.0}
        and bearer
        and not leftover
    )
    print("SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

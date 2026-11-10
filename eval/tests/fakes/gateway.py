"""A fake model gateway for fault-injection runs: an OpenAI-compatible HTTP server that needs no key
and calls no model. It replays recorded replies; it never writes one.

    python eval/tests/fakes/gateway.py --records DIR [--port 8099] [--delay 2.0]

``DIR`` holds numbered ``*.json`` files in the recorder format of ``OpenAIClient(recorder=...)``:
``{"request": {"messages", "tools", "tool_choice"}, "status": 200, "response": <chat body>}``. A
request gets the reply recorded for the same messages, tools and tool choice; a request never seen
before gets the next unused reply whose tool names and tool choice match. A request that nothing
matches gets a 503 that says so, so a stage that outgrows its recording fails loudly instead of
receiving an invented answer. Token usage is the recorded one: counters are never made up here.

A replay finishes a stage only for the table and the code the recording was made on; this module
holds no script for any stage. ``GET /__log`` returns the counts of served and refused requests.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _digest(request: dict[str, Any]) -> str:
    keys = {k: request.get(k) for k in ("messages", "tools", "tool_choice")}
    return hashlib.sha256(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()


def _tool_names(request: dict[str, Any]) -> list[str]:
    return [(t.get("function") or {}).get("name", "") for t in request.get("tools") or []]


def load_records(path: Path) -> list[dict[str, Any]]:
    """The answered records of ``path``, in number order. Errors and retries are not replies."""
    files = sorted(Path(path).glob("*.json"), key=lambda p: (int(p.stem), p.name))
    records = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return [r for r in records if r.get("status") == 200 and r.get("response")]


class Replay:
    """Picks the recorded reply for a request. Safe to call from many threads."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self._records = list(records)
        self._used: set[int] = set()
        self._by_digest: dict[str, int] = {}
        self._lock = threading.Lock()
        self.served = 0
        self.refused = 0

    def reply(self, request: dict[str, Any]) -> dict[str, Any] | None:
        digest = _digest(request)
        with self._lock:
            index = self._by_digest.get(digest)
            if index is None:
                names, choice = _tool_names(request), request.get("tool_choice")
                for i, record in enumerate(self._records):
                    recorded = record.get("request") or {}
                    if (
                        i not in self._used
                        and _tool_names(recorded) == names
                        and recorded.get("tool_choice") == choice
                    ):
                        index = i
                        break
            if index is None:
                self.refused += 1
                return None
            self._used.add(index)
            self._by_digest[digest] = index
            self.served += 1
            return self._records[index]["response"]


def make_server(
    replay: Replay, *, host: str = "0.0.0.0", port: int = 0, delay: float = 0.0
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if self.path.endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": "replay", "object": "model"}]})
            elif self.path == "/__log":
                self._send(200, {"served": replay.served, "refused": replay.refused})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            length = int(self.headers.get("Content-Length") or 0)
            try:
                request = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send(400, {"error": {"message": "the body is not JSON"}})
                return
            if not self.path.endswith("/chat/completions"):
                self._send(404, {"error": {"message": "only chat completions are served"}})
                return
            time.sleep(delay)
            body = replay.reply(request)
            if body is None:
                self._send(
                    503,
                    {
                        "error": {
                            "message": "no recorded reply matches this request; the recording "
                            f"holds {len(replay._records)} replies",
                            "type": "replay_exhausted",
                        }
                    },
                )
                return
            self._send(200, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, required=True, help="folder of recorder files")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds before each reply")
    args = parser.parse_args(argv)
    records = load_records(args.records)
    if not records:
        print(f"no answered record in {args.records}")
        return 2
    server = make_server(Replay(records), host=args.host, port=args.port, delay=args.delay)
    print(f"serving {len(records)} recorded replies on {args.host}:{args.port}")
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

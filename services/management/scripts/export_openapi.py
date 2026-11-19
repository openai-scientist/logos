"""Export the Platform's HTTP API (OpenAPI) for the frontend to diff after a wire change.

Writes `services/management/contract/openapi/platform-openapi.json`. With `--check`, exits 1 when the
file differs from the API the code serves now.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from management.core.config import Settings
from management.main import create_app

TARGET = Path(__file__).resolve().parents[1] / "contract" / "openapi" / "platform-openapi.json"


def render() -> str:
    with tempfile.TemporaryDirectory() as root:
        settings = Settings(
            _env_file=None,
            app_env="test",
            storage_backend="local",
            storage_local_root=root,
            database_url="sqlite+aiosqlite:///:memory:",
            session_signing_secret="openapi-export-only-signing-secret-0123",
        )
        schema = create_app(settings).openapi()
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    text = render()
    if parser.parse_args().check:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != text:
            print(f"{TARGET} is out of date; run scripts/export_openapi.py", file=sys.stderr)
            return 1
        return 0
    TARGET.write_bytes(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

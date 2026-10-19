import json
from pathlib import Path

# The contract documents live in management; this folder only reads them.
CONTRACT_DOCS = (
    Path(__file__).resolve().parents[4] / "services" / "management" / "docs" / "contract"
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

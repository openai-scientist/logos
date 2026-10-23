import json
from pathlib import Path

# The exported contract lives in management; this folder only reads it.
CONTRACT_DOCS = Path(__file__).resolve().parents[4] / "services" / "management" / "contract"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

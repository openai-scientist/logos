"""Service settings from the environment. Model keys and tuning come with each request."""

import os
from dataclasses import dataclass
from pathlib import Path

VERSION = "0.1.0"


@dataclass(frozen=True)
class Settings:
    service_key: str
    store_dir: Path
    host: str = "127.0.0.1"
    port: int = 8003

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.environ.get("OVERSIGHT_SERVICE_KEY", "")
        if len(key) < 32:
            raise RuntimeError("OVERSIGHT_SERVICE_KEY must be set to at least 32 characters")
        return cls(
            service_key=key,
            store_dir=Path(os.environ.get("OVERSIGHT_STORE_DIR", "runs")),
            host=os.environ.get("OVERSIGHT_HOST", "127.0.0.1"),
            port=int(os.environ.get("OVERSIGHT_PORT", "8003")),
        )

"""Infrastructure from the environment, prefix ``<ENGINE_KEY upper>_``. Nothing else is read.

Tunable engine settings come from the Platform with each run (see ``EngineSpec.settings_model``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr, ValidationError


class SettingsError(RuntimeError):
    pass


class Settings(BaseModel):
    service_key: SecretStr
    runs_root: Path = Path("runs")
    port: int = Field(8000, gt=0, lt=65536)

    @classmethod
    def from_env(cls, engine_key: str, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        prefix = engine_key.upper() + "_"
        key = env.get(prefix + "SERVICE_KEY", "")
        if not key:
            raise SettingsError(f"missing environment variable {prefix}SERVICE_KEY")
        values = {
            name: env[prefix + name.upper()]
            for name in ("runs_root", "port")
            if env.get(prefix + name.upper())
        }
        try:
            return cls.model_validate({"service_key": key, **values})
        except ValidationError as exc:
            fields = ", ".join(str(e["loc"][0]) for e in exc.errors())
            raise SettingsError(f"invalid environment setting: {fields}") from None

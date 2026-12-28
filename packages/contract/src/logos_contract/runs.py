from typing import Any, Literal

from pydantic import ConfigDict, Field, SecretStr

from .base import ContractModel


class ModelConfig(ContractModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    provider: Literal["openai_compatible"]
    base_url: str | None = None
    model: str = Field(min_length=1)
    api_key: SecretStr | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def identity(self) -> tuple[str, str]:
        return self.provider, self.model

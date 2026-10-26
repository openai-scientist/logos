from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, StringConstraints


class RunnerCreate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class RunnerItem(BaseModel):
    id: str
    name: str
    created_at: datetime
    last_seen_at: datetime | None
    online: bool
    revoked: bool


class RunnerCreated(BaseModel):
    id: str
    name: str
    token: str
    created_at: datetime

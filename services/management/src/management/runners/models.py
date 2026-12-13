from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


class CloudWorkerSeen(Base):
    """When the cloud worker last called the Platform: the one row `cloud`, so a queued job can
    say that nobody is online to run it."""

    __tablename__ = "cloud_worker_seen"

    name: Mapped[str] = mapped_column(String(16), primary_key=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

"""Short-lived per-request collection progress; no data or upload contents are stored here."""

from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from uuid import UUID, uuid4

from management.core.errors import APIError


@dataclass
class Progress:
    project_id: UUID
    user_id: UUID
    files: list[dict]
    status: str = "waiting"
    started: float = field(default_factory=monotonic)
    completed: float | None = None
    dataset_id: str | None = None
    version_id: str | None = None
    lock: Lock = field(default_factory=Lock)

    def snapshot(self):
        with self.lock:
            return {
                "status": self.status,
                "files": [dict(item) for item in self.files],
                "dataset_id": self.dataset_id,
                "version_id": self.version_id,
            }

    def update(self, index: int, status: str):
        with self.lock:
            if self.status == "processing":
                self.files[index]["status"] = status

    def finish(self, status: str, dataset_id=None, version_id=None):
        with self.lock:
            self.status = status
            self.dataset_id = str(dataset_id) if dataset_id else None
            self.version_id = str(version_id) if version_id else None
            self.completed = monotonic()
            if status == "committed":
                for item in self.files:
                    item["status"] = "committed"
            elif status == "failed":
                for item in self.files:
                    if item["status"] != "failed":
                        item["status"] = (
                            "not_processed" if item["status"] == "waiting" else "rolled_back"
                        )
            elif status in ("cancelled", "unknown"):
                for item in self.files:
                    item["status"] = status

    def claim(self, names: list[str]):
        with self.lock:
            if self.status != "waiting":
                raise APIError(
                    409, "PROGRESS_ALREADY_USED", "This upload progress ID is already in use."
                )
            if names != [item["name"] for item in self.files]:
                raise APIError(
                    422, "PROGRESS_FILES_MISMATCH", "Upload files differ from the progress request."
                )
            self.status = "processing"


class ProgressRegistry:
    def __init__(self):
        self.items: dict[UUID, Progress] = {}
        self.lock = Lock()

    def create(self, project_id: UUID, user_id: UUID, names: list[str]):
        with self.lock:
            now = monotonic()
            self.items = {
                k: v for k, v in self.items.items() if now - (v.completed or v.started) < 7200
            }
            if len(self.items) >= 1000:
                raise APIError(
                    503, "PROGRESS_UNAVAILABLE", "Upload progress is temporarily unavailable."
                )
            ident = uuid4()
            self.items[ident] = Progress(
                project_id, user_id, [{"name": name, "status": "waiting"} for name in names]
            )
            return ident

    def get(self, ident: UUID, project_id: UUID, user_id: UUID):
        with self.lock:
            item = self.items.get(ident)
            if item is not None and monotonic() - (item.completed or item.started) >= 7200:
                del self.items[ident]
                item = None
        if item is None or item.project_id != project_id or item.user_id != user_id:
            raise APIError(404, "PROGRESS_NOT_FOUND", "Upload progress is unavailable.")
        return item


def registry_of(state):
    if not hasattr(state, "collection_progress"):
        state.collection_progress = ProgressRegistry()
    return state.collection_progress

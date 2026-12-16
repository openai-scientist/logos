"""Which project files the paper index can read."""

from pathlib import PurePosixPath

from management.projects.models import ProjectFile

TEXT_EXTENSIONS = frozenset(
    {".pdf", ".docx", ".md", ".txt", ".rst", ".tex", ".json", ".yaml", ".yml"}
)
TABULAR_EXTENSIONS = frozenset({".csv", ".tsv", ".xlsx"})
TABULAR_MAX_BYTES = 5 * 1024 * 1024


def index_supported(file: ProjectFile) -> bool:
    suffix = PurePosixPath(file.original_filename).suffix.lower()
    kinds = {".pdf": "pdf", ".docx": "docx", ".csv": "csv", ".tsv": "csv", ".xlsx": "excel"}
    return file.kind == kinds.get(suffix, "text") and (
        suffix in TEXT_EXTENSIONS
        or (suffix in TABULAR_EXTENSIONS and file.size_bytes <= TABULAR_MAX_BYTES)
    )

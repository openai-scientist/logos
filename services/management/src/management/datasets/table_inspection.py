"""Check that an uploaded SPSS, Stata, TSV or zip file holds a dataset, and read its shape."""

import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO

import pyreadstat

from management.datasets.csv_inspection import CsvSummary, InvalidCsv, check_header, inspect_csv

# File types the Platform reads, by extension; `.zip` takes the type of the file inside it.
DATA_TYPES = {
    ".csv": "CSV",
    ".tsv": "CSV",
    ".xlsx": "Excel",
    ".sav": "SPSS",
    ".zsav": "SPSS",
    ".dta": "Stata",
}
ZIP_DATA_EXTENSIONS = (".csv", ".tsv", ".sav", ".zsav", ".dta")
MAX_ZIP_MEMBERS = 20
ZIP_SIZE_FACTOR = 20


def extension_of(filename: str) -> str:
    return PurePosixPath(filename).suffix.lower()


def inspect_statistical(handle: IO[bytes], extension: str) -> CsvSummary:
    """The rows and variables of an SPSS or Stata file, read from a temporary copy of it."""
    reader = pyreadstat.read_dta if extension == ".dta" else pyreadstat.read_sav
    handle.seek(0)
    # An ASCII path of our own: pyreadstat opens the path itself.
    with tempfile.TemporaryDirectory(prefix="logos-ds-") as folder:
        path = Path(folder) / f"data{extension}"
        with path.open("wb") as target:
            shutil.copyfileobj(handle, target)
        try:
            _, meta = reader(str(path), metadataonly=True)
            rows = meta.number_rows
            if not rows:
                # Some files do not say how many rows they hold: count them.
                frame, meta = reader(str(path))
                rows = len(frame)
            names = [str(name) for name in meta.column_names]
        except Exception as exc:
            raise InvalidCsv("The file is not a readable SPSS or Stata data file") from exc
    columns = check_header(names)
    if rows == 0:
        raise InvalidCsv("The file has variables but no data rows")
    return CsvSummary(row_count=int(rows), column_names=columns)


def inspect_tsv(handle: IO[bytes]) -> CsvSummary:
    return inspect_csv(handle, delimiter="\t")


def inspect_by_extension(handle: IO[bytes], extension: str) -> CsvSummary:
    if extension == ".csv":
        return inspect_csv(handle)
    if extension == ".tsv":
        return inspect_tsv(handle)
    return inspect_statistical(handle, extension)


def _unsafe_name(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def _is_junk(name: str) -> bool:
    """A macOS resource fork (`__MACOSX/`) or a hidden file; the engine skips them too."""
    path = PurePosixPath(name.replace("\\", "/"))
    return "__MACOSX" in path.parts[:-1] or path.name.startswith(".")


def inspect_zip(handle: IO[bytes], max_upload_bytes: int) -> tuple[CsvSummary, str]:
    """The shape of the data file inside a zip, and its extension.

    Refuses encrypted members, more than 20 members, member paths that leave the folder,
    and a total uncompressed size above 20 times the upload limit.
    """
    handle.seek(0)
    try:
        with zipfile.ZipFile(handle) as archive:
            members = archive.infolist()
            if len(members) > MAX_ZIP_MEMBERS:
                raise InvalidCsv(f"The zip file has more than {MAX_ZIP_MEMBERS} files")
            if any(member.flag_bits & 0x1 for member in members):
                raise InvalidCsv("The zip file is password protected")
            if any(_unsafe_name(member.filename) for member in members):
                raise InvalidCsv("The zip file has a file name that leaves its folder")
            if sum(member.file_size for member in members) > max_upload_bytes * ZIP_SIZE_FACTOR:
                raise InvalidCsv("The zip file is too large once unpacked")
            candidates = [
                member
                for member in members
                if not member.is_dir()
                and extension_of(member.filename) in ZIP_DATA_EXTENSIONS
                and not _is_junk(member.filename)
            ]
            if not candidates:
                raise InvalidCsv(
                    "The zip file has no data file (" + ", ".join(ZIP_DATA_EXTENSIONS) + ")"
                )
            data = max(candidates, key=lambda member: member.file_size)
            extension = extension_of(data.filename)
            with archive.open(data) as member:
                if extension in (".csv", ".tsv"):
                    return inspect_by_extension(member, extension), extension
                return inspect_statistical(member, extension), extension
    except zipfile.BadZipFile as exc:
        raise InvalidCsv("The file is not a valid zip file") from exc
    except (NotImplementedError, RuntimeError, EOFError) as exc:
        raise InvalidCsv("The zip file cannot be read") from exc

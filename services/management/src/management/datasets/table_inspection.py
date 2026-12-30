"""Check that an uploaded SPSS, Stata, TSV or zip file holds a dataset, and read its shape."""

import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO, Any

import pyreadstat
from logos_contract.jobs import MAX_UNPACKED_BYTES
from logos_dataset.layers import ReadError, delimiter_of, encoding_of, read_arff

from management.datasets.csv_inspection import CsvSummary, InvalidCsv, check_header, inspect_csv

# The header line is read this far to find its delimiter; a longer line is cut, not refused.
_HEADER_BYTES = 1024 * 1024

# File types the Platform reads, by extension; `.zip` takes the type of the file inside it.
DATA_TYPES = {
    ".csv": "CSV",
    ".tsv": "CSV",
    ".arff": "CSV",  # OpenML's text tables follow the project's CSV intake policy.
    ".xlsx": "Excel",
    ".sav": "SPSS",
    ".zsav": "SPSS",
    ".dta": "Stata",
}
# The types this service reads itself, inside a zip and into an Intake: every type but Excel.
ZIP_DATA_EXTENSIONS = tuple(e for e in DATA_TYPES if DATA_TYPES[e] != "Excel")
MAX_ZIP_MEMBERS = 20
ZIP_SIZE_FACTOR = 20
# The largest data file a run reads from a zip: an upload above it would pass here and fail
# every run.
MAX_ZIP_MEMBER_BYTES = MAX_UNPACKED_BYTES


def extension_of(filename: str) -> str:
    return PurePosixPath(filename).suffix.lower()


class ZipMemberTooLarge(InvalidCsv):
    """The data file in the zip is larger than the dataset engine reads."""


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


def text_delimiter(handle: IO[bytes], extension: str) -> str:
    """The delimiter of a text table (``delimiter_of``), in the encoding the Intake reads it in
    (``encoding_of``). Leaves the file at position 0."""
    handle.seek(0)
    head = handle.read(_HEADER_BYTES)
    handle.seek(0)
    return delimiter_of(head.decode(encoding_of(head), errors="replace"), extension)


def inspect_by_extension(handle: IO[bytes], extension: str) -> CsvSummary:
    if extension == ".arff":
        handle.seek(0)
        try:
            frame = read_arff(handle.read()).frame
        except ReadError as error:
            raise InvalidCsv(str(error)) from error
        names = check_header(list(frame.columns))
        if frame.empty:
            raise InvalidCsv("The file has variables but no data rows")
        return CsvSummary(row_count=len(frame), column_names=names)
    if extension in (".csv", ".tsv"):
        return inspect_csv(handle, delimiter=text_delimiter(handle, extension))
    return inspect_statistical(handle, extension)


def _unsafe_name(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def _is_junk(name: str) -> bool:
    """A macOS resource fork (`__MACOSX/`) or a hidden file; never read."""
    path = PurePosixPath(name.replace("\\", "/"))
    return "__MACOSX" in path.parts[:-1] or path.name.startswith(".")


def zip_data_member(members: list[zipfile.ZipInfo]) -> zipfile.ZipInfo | None:
    """The data file of a zip: the largest data file that is not a macOS or hidden file.

    The one rule for upload and preview."""
    candidates = [
        member
        for member in members
        if not member.is_dir()
        and extension_of(member.filename) in ZIP_DATA_EXTENSIONS
        and not _is_junk(member.filename)
    ]
    return max(candidates, key=lambda member: member.file_size, default=None)


def inspect_zip(handle: IO[bytes], max_upload_bytes: int) -> tuple[CsvSummary, str, dict[str, Any]]:
    """The shape of the data file inside a zip, its extension, and which file it is beside the
    others the zip holds.

    Refuses encrypted members, more than 20 members, member paths that leave the folder,
    a total uncompressed size above 20 times the upload limit, and a data file above
    MAX_ZIP_MEMBER_BYTES.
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
            data = zip_data_member(members)
            if data is None:
                raise InvalidCsv(
                    "The zip file has no data file (" + ", ".join(ZIP_DATA_EXTENSIONS) + ")"
                )
            if data.file_size > MAX_ZIP_MEMBER_BYTES:
                raise ZipMemberTooLarge(
                    f"The data file in the zip is too large once unpacked "
                    f"(at most {MAX_ZIP_MEMBER_BYTES} bytes)"
                )
            extension = extension_of(data.filename)
            held = [m.filename for m in members if not m.is_dir() and not _is_junk(m.filename)]
            which = {
                "file_read": data.filename,
                "files_not_read": [name for name in held if name != data.filename],
            }
            with archive.open(data) as member:
                if extension in (".csv", ".tsv", ".arff"):
                    return inspect_by_extension(member, extension), extension, which
                return inspect_statistical(member, extension), extension, which
    except zipfile.BadZipFile as exc:
        raise InvalidCsv("The file is not a valid zip file") from exc
    except (NotImplementedError, RuntimeError, EOFError) as exc:
        raise InvalidCsv("The zip file cannot be read") from exc

"""Which character separates the cells of a delimited text table.

The Platform checks an upload with it and the tables package reads the file with it, so the
columns the Platform stores are the columns every engine reads. A ``.tsv`` is tab-separated. A
``.csv`` is separated by whichever of comma, semicolon, tab or pipe its header line holds most
often, comma on a tie: many repositories publish ``;`` files under ``.csv``, and read with a comma
each of their rows would be one cell. The independent recomputation reads a file by the same rule
with its own code.

The content hash (``data_content``) keeps its fixed comma rule; it only counts runs on one file.
"""

from pathlib import PurePosixPath

__all__ = ["delimiter_of"]

_CANDIDATES = ",;\t|"


def delimiter_of(header_line: str, filename: str) -> str:
    """The cell separator of a delimited text file named ``filename`` whose first line is
    ``header_line``."""
    if PurePosixPath(filename.replace("\\", "/")).suffix.lower() == ".tsv":
        return "\t"
    return max(_CANDIDATES, key=header_line.count)

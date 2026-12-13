"""The real tables of the live scenarios beside Bank Marketing, as the researcher uploads them:
Breast Cancer Wisconsin (original), whose file has no header."""

from __future__ import annotations

from pathlib import Path

from logos_eval.s1 import tables

BCW_FILE = "breast-cancer-wisconsin.data"
#: the header the file lacks, from its documentation (``breast-cancer-wisconsin.names``, item 7)
BCW_COLUMNS = (
    "Sample code number",
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
    "Class",
)
#: the id of a sample, repeated across rows: an identifier, never a predictor
BCW_ID = "Sample code number"
#: 2 for benign, 4 for malignant
BCW_OUTCOME = "Class"
#: the only column whose missing cells the file writes as "?"
BCW_MISSING = "Bare Nuclei"


def bcw_csv(path: Path) -> bytes:
    """The S1 table of the file (cells as written, "?" included) under its documented header."""
    frame = tables.table(path)
    frame.columns = list(BCW_COLUMNS)
    return frame.to_csv(index=False, lineterminator="\n").encode()

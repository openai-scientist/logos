"""Download the data of the MVP tier into the layout ``eval/s1/build_key.py`` reads.

The sources are the ones the key names: UCI archives 15, 17, 109, 165 and 222, California
Housing as scikit-learn fetches it, and the imbalanced-learn tables on Zenodo."""

from __future__ import annotations

import io
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np

UCI = "https://archive.ics.uci.edu/static/public/{}.zip"
ARCHIVES = {  # folder under x/ -> archive
    "bcw_orig": UCI.format("15/breast+cancer+wisconsin+original"),
    "bcw_diag": UCI.format("17/breast+cancer+wisconsin+diagnostic"),
    "wine": UCI.format("109/wine"),
    "concrete": UCI.format("165/concrete+compressive+strength"),
    "bank": UCI.format("222/bank+marketing"),
}
CALIFORNIA = "https://ndownloader.figshare.com/files/5976036"
ZENODO = "https://zenodo.org/records/61452/files/benchmark-imbalanced-learn.tar.gz"


def download(url: str) -> bytes:
    print(f"fetching {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "bench-fetch"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def unzip(data: bytes, folder: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(folder)


def fetch(raw: Path) -> None:
    for name, url in ARCHIVES.items():
        unzip(download(url), raw / "x" / name)
    # the bank archive holds two archives, each in a folder of its own name
    for name in ("bank", "bank-additional"):
        folder = raw / "x" / "bank"
        unzip((folder / f"{name}.zip").read_bytes(), folder / name)

    with tarfile.open(fileobj=io.BytesIO(download(CALIFORNIA))) as archive:
        member = archive.extractfile("CaliforniaHousing/cal_housing.data")
        assert member is not None
        table = np.loadtxt(member, delimiter=",")
    (raw / "sk").mkdir(parents=True, exist_ok=True)
    # the column order and compression of sklearn.datasets.fetch_california_housing
    joblib.dump(
        table[:, [8, 7, 2, 3, 4, 5, 6, 1, 0]], raw / "sk" / "cal_housing_py3.pkz", compress=6
    )

    with tarfile.open(fileobj=io.BytesIO(download(ZENODO))) as archive:
        archive.extractall(raw / "sk" / "zenodo", filter="data")

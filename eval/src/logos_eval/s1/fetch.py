"""Download the data of the MVP tier into the layout ``eval/s1/build_key.py`` reads, and of the
tier ``p60`` as one CSV and one document per table, under ``p60/<name>/``.

The sources are the ones the keys name: UCI archives, California Housing as scikit-learn fetches
it, the imbalanced-learn tables on Zenodo and, for ``p60``, OpenML, scikit-learn's diabetes and
tables generated with fixed seeds."""

from __future__ import annotations

import io
import json
import re
import tarfile
import tempfile
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, make_classification

from logos_eval.s1 import tables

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


def california(folder: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(download(CALIFORNIA))) as archive:
        member = archive.extractfile("CaliforniaHousing/cal_housing.data")
        assert member is not None
        table = np.loadtxt(member, delimiter=",")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cal_housing_py3.pkz"
    # the column order and compression of sklearn.datasets.fetch_california_housing
    joblib.dump(table[:, [8, 7, 2, 3, 4, 5, 6, 1, 0]], path, compress=6)
    return path


def fetch(raw: Path) -> None:
    for name, url in ARCHIVES.items():
        unzip(download(url), raw / "x" / name)
    # the bank archive holds two archives, each in a folder of its own name
    for name in ("bank", "bank-additional"):
        folder = raw / "x" / "bank"
        unzip((folder / f"{name}.zip").read_bytes(), folder / name)

    california(raw / "sk")
    with tarfile.open(fileobj=io.BytesIO(download(ZENODO))) as archive:
        archive.extractall(raw / "sk" / "zenodo", filter="data")


# ---- the tier p60 -----------------------------------------------------------------------------

OPENML = "https://www.openml.org/api/v1/json/data/{}"
OPENML_SETS = {"electricity": 151, "transfusion": 1464, "creditcard": 1597, "diamonds": 42225}
IMBLEARN = {  # table -> its number in the Zenodo archive
    "ecoli": 1,
    "optical_digits": 2,
    "satimage": 3,
    "pen_digits": 4,
    "abalone": 5,
    "spectrometer": 7,
    "oil": 18,
    "mammography": 25,
}
#: table -> (archive, file in it, separator, whether the file has a header, its document)
UCI_SETS: dict[str, tuple[str, str, str, bool, str | None]] = {
    "bcw_diag": ("17/breast+cancer+wisconsin+diagnostic", "wdbc.data", ",", False, "wdbc.names"),
    "wine": ("109/wine", "wine.data", ",", False, "wine.names"),
    "adult": ("2/adult", "adult.data", ",", False, "adult.names"),
    "german": ("144/statlog+german+credit+data", "german.data", " ", False, "german.doc"),
    "mushroom": ("73/mushroom", "agaricus-lepiota.data", ",", False, "agaricus-lepiota.names"),
    "auto_mpg": ("9/auto+mpg", "auto-mpg.data", r"\s+", False, "auto-mpg.names"),
    "yacht": ("243/yacht+hydrodynamics", "yacht_hydrodynamics.data", r"\s+", False, None),
    "airfoil": ("291/airfoil+self+noise", "airfoil_self_noise.dat", r"\s+", False, None),
}
#: the documents of the tables whose archive ships none
WRITTEN = {
    "yacht": "UCI Yacht Hydrodynamics. No header. col0 to col5 are hull and speed settings: "
    "longitudinal position of the centre of buoyancy, prismatic coefficient, length-displacement "
    "ratio, beam-draught ratio, length-beam ratio, Froude number. col6 is the outcome: residuary "
    "resistance per unit weight of displacement.\n",
    "airfoil": "UCI Airfoil Self-Noise. No header. col0 frequency (Hz), col1 angle of attack "
    "(degrees), col2 chord length (m), col3 free-stream velocity (m/s), col4 suction side "
    "displacement thickness (m). col5 is the outcome: scaled sound pressure level (dB).\n",
    "energy": "UCI Energy Efficiency: simulated buildings. X1 relative compactness, X2 surface "
    "area, X3 wall area, X4 roof area, X5 overall height, X6 orientation, X7 glazing area, X8 "
    "glazing area distribution. Y1 heating load and Y2 cooling load are the outcomes.\n",
}
POINTS = {  # table -> its document
    "points_a": "1000 rows. x0 to x5 are measurements without a unit; y is a class, 0 or 1.\n",
    "points_b": "4000 rows. x0 to x5 are measurements without a unit; y is a class, 0 or 1.\n",
    "points_c": "1000 rows. x0 to x3 are measurements without a unit; y is a number.\n",
}


def points(name: str) -> pd.DataFrame:
    """The generated tables of p60, each from a fixed seed."""
    if name == "points_c":
        rng = np.random.default_rng(60)
        x = rng.uniform(0, 1, size=(1000, 4))
        # the spread of the noise grows with x0
        y = 3 * x[:, 0] + 2 * x[:, 1] + rng.normal(0, 1, 1000) * (0.05 + 2 * x[:, 0])
        frame = pd.DataFrame(x.round(5), columns=[f"x{i}" for i in range(4)])
        frame["y"] = y.round(5)
        return frame
    rows, weights, seed = (1000, None, 61) if name == "points_a" else (4000, [0.95, 0.05], 62)
    x, y = make_classification(
        n_samples=rows,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        weights=weights,
        random_state=seed,
    )
    frame = pd.DataFrame(x.round(5), columns=[f"x{i}" for i in range(6)])
    frame["y"] = y
    return frame


def read_text_table(path: Path, separator: str, header: bool) -> pd.DataFrame:
    """The cells as written; a file without a header gets col0, col1, ..."""
    frame = pd.read_csv(
        path,
        sep=separator,
        header=0 if header else None,
        dtype=str,
        keep_default_na=False,
        skipinitialspace=True,
    )
    if not header:
        frame.columns = [f"col{i}" for i in range(frame.shape[1])]
    return frame


def read_arff(data: bytes) -> pd.DataFrame:
    """A dense ARFF file: the names of ``@attribute``, then the rows after ``@data``."""
    names = []
    stream = io.BytesIO(data)  # read in place: a decoded copy of a large file would not fit
    for line in iter(stream.readline, b""):
        text = line.decode("utf-8", errors="replace").strip()
        if found := re.match(r"""@attribute\s+('[^']*'|"[^"]*"|\S+)""", text, re.IGNORECASE):
            names.append(found[1].strip("'\""))
        elif text.lower().startswith("@data"):
            break
    return pd.read_csv(
        stream,
        header=None,
        names=names,
        quotechar="'",
        comment="%",
        dtype=str,
        keep_default_na=False,
    )


def save(raw: Path, name: str, frame: pd.DataFrame, document: str) -> None:
    folder = raw / "p60" / name
    folder.mkdir(parents=True, exist_ok=True)
    data = frame.to_csv(index=False, lineterminator="\n")
    (folder / f"{name}.csv").write_bytes(data.encode())
    (folder / f"{name}.names").write_bytes(document.replace("\r\n", "\n").encode())


def fetch_p60(raw: Path) -> None:
    def found(folder: Path, name: str) -> Path:
        return next(folder.rglob(name))

    def text(path: Path) -> str:
        return path.read_text(encoding="utf-8-sig", errors="replace")

    def archive(spot: str, work: Path) -> Path:
        folder = work / spot.split("/")[0]
        unzip(download(UCI.format(spot)), folder)
        return folder

    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        for name, (spot, file, separator, header, document) in UCI_SETS.items():
            folder = archive(spot, work)
            frame = read_text_table(found(folder, file), separator, header)
            save(raw, name, frame, text(found(folder, document)) if document else WRITTEN[name])

        folder = archive("222/bank+marketing", work)
        unzip((folder / "bank-additional.zip").read_bytes(), folder / "extra")
        frame = read_text_table(found(folder, "bank-additional-full.csv"), ";", True)
        save(raw, "uci_bank", frame, text(found(folder, "bank-additional-names.txt")))

        folder = archive("186/wine+quality", work)
        parts = [
            read_text_table(found(folder, f"winequality-{c}.csv"), ";", True).assign(wine_type=c)
            for c in ("red", "white")
        ]
        save(raw, "wine_quality", pd.concat(parts), text(found(folder, "winequality.names")))

        folder = archive("165/concrete+compressive+strength", work)
        frame = pd.read_excel(found(folder, "Concrete_Data.xls"))
        save(raw, "concrete", frame, text(found(folder, "Concrete_Readme.txt")))

        folder = archive("242/energy+efficiency", work)
        frame = pd.read_excel(found(folder, "ENB2012_data.xlsx"))
        frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="all")
        save(raw, "energy", frame, WRITTEN["energy"])

        descriptions = resources.files("sklearn.datasets.descr")
        save(
            raw,
            "diabetes",
            load_diabetes(as_frame=True, scaled=False).frame,
            (descriptions / "diabetes.rst").read_text(encoding="utf-8"),
        )
        save(
            raw,
            "california",
            tables.table(california(work / "california")),
            (descriptions / "california_housing.rst").read_text(encoding="utf-8"),
        )

        unzipped = work / "zenodo"
        with tarfile.open(fileobj=io.BytesIO(download(ZENODO))) as zenodo:
            zenodo.extractall(unzipped, filter="data")
        readme = text(found(unzipped, "README.rst"))
        for name, number in IMBLEARN.items():
            save(raw, name, tables.table(found(unzipped, f"x{number}data.npz")), readme)

    for name, number in OPENML_SETS.items():
        described = json.loads(download(OPENML.format(number)))["data_set_description"]
        save(raw, name, read_arff(download(described["url"])), described["description"])
    for name, document in POINTS.items():
        save(raw, name, points(name), document)

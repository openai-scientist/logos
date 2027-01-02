"""The public tables of the bench: one CSV and the official documentation per table, under
``.cache/bench/public``, each checked against the sha256 ``eval/topics.json`` froze.

The sources are the ones the topics and the spec sheet name: UCI archives, OpenML, the
imbalanced-learn tables on Zenodo, California Housing and scikit-learn's diabetes, and three tables
generated from fixed seeds. Every file downloaded is kept as it came under ``.cache/bench/raw``,
with its URL, sha256 and download date, so a table is built again offline. Nothing here is
committed."""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, make_classification

ROOT = Path(__file__).resolve().parents[3]
#: ``BENCH_CACHE`` points the bench at another checkout's evidence (a worktree reading the main one)
CACHE = Path(os.environ.get("BENCH_CACHE") or ROOT / ".cache" / "bench")
PUBLIC = CACHE / "public"
#: every file as downloaded, and ``index.json``: url -> file, sha256, size, download date
RAW = CACHE / "raw"
TOPICS = ROOT / "eval" / "topics.json"
#: the spec sheet of the 45 tables: it freezes the tables no topic names
SPEC = ROOT / "eval" / "tables" / "spec.json"
#: the UCI pages of the bench's UCI tables, as the UCI API gave them (``build.py sources``)
UCI_PAGES = ROOT / "eval" / "tables" / "uci_pages.json"
AGENT = "logos-eval/1.0"

UCI = "https://archive.ics.uci.edu/static/public/{}.zip"
ZENODO = "https://zenodo.org/records/61452/files/benchmark-imbalanced-learn.tar.gz"


OPENML = "https://www.openml.org/api/v1/json/data/{}"
OPENML_SETS = {
    "electricity": 151,
    "transfusion": 1464,
    "creditcard": 1597,
    "diamonds": 42225,
    # the OpenML tables of spec 5 that passed the input audit (eval/tables/build.py picks them;
    # their hashes are in SPEC)
    "dresses_sales": 23381,
    "sick": 38,
    "qsar_fish_toxicity": 44970,
    "nyc_taxi_green_dec_2016": 42729,
    "phishingwebsites": 4534,
    "miceprotein": 40966,
    "us_crime": 42730,
    "wilt": 40983,
    "fps_benchmark": 44992,
}
#: tables outside the 45, first brought in for the second comparison, six from kings_county on for
#: the third, eight from bike_sharing on for the fourth, five from telco_churn on for the trial
#: after it: no code, test, fix or run had met them (``unseen.json`` freezes them)
UNSEEN_SETS = {
    "miami_housing": 44983,
    "cps88wages": 44984,
    "moneyball": 41021,
    "health_insurance": 44993,
    "video_transcoding": 44974,
    "kings_county": 44989,
    "brazilian_houses": 44990,
    "fifa": 45012,
    "grid_stability": 44973,
    "auction_verification": 44958,
    "cars": 44994,
    "bike_sharing": 42712,
    "avocado_sales": 41210,
    "news_popularity": 4545,
    "cpu_activity": 44978,
    "plasma_retinol": 511,
    "protein_structure": 44963,
    "naval_propulsion": 44969,
    "robot_arm": 44980,
    "telco_churn": 42178,
    "no_shows": 43439,
    "black_friday": 41540,
    "house_prices": 42165,
    "ibm_staff": 43896,
}
UNSEEN = ROOT / "eval" / "tables" / "unseen.json"
#: columns taken out of an OpenML table beside the ones OpenML marks ``ignore_attribute``
#: (plans/benchmark/history/input-audit.md, section 2, finding 5)
OPENML_DROP = {
    # tip_amount is part of total_amount: OpenML's description says to leave it out
    "nyc_taxi_green_dec_2016": ["total_amount"],
    # the cross-validation fold of the original study, not a property of a community
    "us_crime": ["fold"],
    "house_prices": ["Id"],  # the row's number
}
#: OpenML columns named V2, V3, ... whose names OpenML's own description gives, in order
OPENML_NAMES = {
    # "The attributes present analyzed are: Recommendation, Style, Price, Rating, Size, Season,
    # NeckLine, SleeveLength, waiseline, Material, FabricType, Decoration, Pattern, Type. In this
    # dataset they are named Class(target) and then subsequently V2 - V13." Pattern Type is one
    # attribute ("Pattern type:" in the attribute list); Class keeps its name, the description
    # names it.
    "dresses_sales": {
        "says": "In this dataset they are named Class(target) and then subsequently V2 - V13.",
        "names": {
            f"V{i}": n
            for i, n in enumerate(
                [
                    "Style",
                    "Price",
                    "Rating",
                    "Size",
                    "Season",
                    "NeckLine",
                    "SleeveLength",
                    "waiseline",
                    "Material",
                    "FabricType",
                    "Decoration",
                    "Pattern Type",
                ],
                start=2,
            )
        },  # fmt: skip
    },
}
#: the UCI page an OpenML table was copied from, added to OpenML's description: the page names
#: the columns the description does not
OPENML_UCI_PAGE = {"phishingwebsites": 327, "miceprotein": 342, "us_crime": 183}
#: the TLC data dictionary OpenML's description of the taxi table sends to; it names the columns
TLC_GREEN = "https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_green.pdf"
#: what a description says of a run of columns, written out name by name
OPENML_RUNS = {
    "creditcard": (
        "Features V1, V2, ... V28 are the principal components obtained with PCA",
        "[Added by the benchmark for its intake check only; not in the source and never sent "
        "to the agent.] The run 'V1, V2, ... V28' of the description above, written out: "
        + ", ".join(f"V{i}" for i in range(1, 29))
        + ". Each is one principal component obtained with PCA; the source gives no other "
        "meaning (confidentiality).",
    ),
}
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
#: the column names of a file without a header, in the file's order: the variables table of the
#: table's UCI page (the page lists auto_mpg's displacement first; auto-mpg.names gives the order).
#: Yacht's page has an empty variables table: its names are those of the page's variable
#: information. Airfoil keeps col0..col5: its written document names each one.
UCI_COLUMNS: dict[str, list[str]] = {
    "bcw_diag": ["ID", "Diagnosis"]
    + [
        f"{m}{k}"
        for k in (1, 2, 3)
        for m in ("radius", "texture", "perimeter", "area", "smoothness", "compactness",
                  "concavity", "concave_points", "symmetry", "fractal_dimension")
    ],  # fmt: skip
    "wine": ["class", "Alcohol", "Malicacid", "Ash", "Alcalinity_of_ash", "Magnesium",
             "Total_phenols", "Flavanoids", "Nonflavanoid_phenols", "Proanthocyanins",
             "Color_intensity", "Hue", "0D280_0D315_of_diluted_wines", "Proline"],
    "adult": ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
              "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
              "hours-per-week", "native-country", "income"],
    "german": [*(f"Attribute{i}" for i in range(1, 21)), "class"],
    "mushroom": ["poisonous", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
                 "gill-attachment", "gill-spacing", "gill-size", "gill-color", "stalk-shape",
                 "stalk-root", "stalk-surface-above-ring", "stalk-surface-below-ring",
                 "stalk-color-above-ring", "stalk-color-below-ring", "veil-type", "veil-color",
                 "ring-number", "ring-type", "spore-print-color", "population", "habitat"],
    "auto_mpg": ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration",
                 "model_year", "origin", "car_name"],
    "yacht": ["Longitudinal position of the center of buoyancy", "Prismatic coefficient",
              "Length-displacement ratio", "Beam-draught ratio", "Length-beam ratio",
              "Froude number", "Residuary resistance per unit weight of displacement"],
}  # fmt: skip
#: the tables put in after the input audit (plans/benchmark/history/input-audit.md, section 7). A
#: table comes from the zip of its UCI page, or from the page's ``data.csv`` when UCI ships no zip.
#: archive: the zip's name on UCI; file: the table in it (a pattern for several, joined in name
#: order); inner: a zip inside the zip; drop: columns that are no data (a written-out row index)
UCI_NEW: dict[str, dict[str, Any]] = {
    "appendicitis": {"id": 938},
    "support2": {"id": 880},
    "beijing_air": {
        "id": 501,
        "archive": "beijing+multi+site+air+quality+data",
        "inner": "PRSA2017_Data_20130301-20170228.zip",
        "file": "PRSA_Data_*.csv",
    },
    "student_dropout": {
        "id": 697,
        "archive": "predict+students+dropout+and+academic+success",
        "file": "data.csv",
        "separator": ";",
    },
    "thyroid_recurrence": {
        "id": 915,
        "archive": "differentiated+thyroid+cancer+recurrence",
        "file": "Thyroid_Diff.csv",
    },
    "cdc_diabetes": {"id": 891},
    "rt_iot2022": {"id": 942, "archive": "rt-iot2022", "file": "RT_IOT2022", "drop": [""]},
    "tetouan_power": {
        "id": 849,
        "archive": "power+consumption+of+tetouan+city",
        "file": "Tetuan City power consumption.csv",
    },
    "seoul_bike": {
        "id": 560,
        "archive": "seoul+bike+sharing+demand",
        "file": "SeoulBikeData.csv",
        "encoding": "cp1252",
    },
    "cirrhosis": {
        "id": 878,
        "archive": "cirrhosis+patient+survival+prediction+dataset-1",
        "file": "cirrhosis.csv",
    },
    "garment_productivity": {
        "id": 597,
        "archive": "productivity+prediction+of+garment+employees",
        "file": "garments_worker_productivity.csv",
    },
    # in place of the tables whose licence stays unclear, or whose columns no document names
    # (eval/tables/build.py, REMOVED and LEFT_45)
    "student_performance": {
        "id": 320,
        "archive": "student+performance",
        "inner": "student.zip",
        "file": "student-por.csv",
        "separator": ";",
    },
    "parkinsons_telemonitoring": {
        "id": 189,
        "archive": "parkinsons+telemonitoring",
        "file": "parkinsons_updrs.data",
    },
    # each file writes its row number first, under no header name: pandas reads it as the index
    # and the join leaves it out
    "occupancy_detection": {"id": 357, "archive": "occupancy+detection", "file": "datat*.txt"},
    "dry_bean": {
        "id": 602,
        "archive": "dry+bean+dataset",
        "file": "Dry_Bean_Dataset.arff",
        "format": "arff",
    },
    "real_estate_valuation": {
        "id": 477,
        "archive": "real+estate+valuation+data+set",
        "file": "Real estate valuation data set.xlsx",
        "format": "excel",
    },
    "obesity_levels": {
        "id": 544,
        "archive": "estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition",
        "file": "ObesityDataSet_raw_and_data_sinthetic.csv",
    },
    # one line a sequence: class, instance name, then the 60 bases in one field
    "splice_junction": {
        "id": 69,
        "archive": "molecular+biology+splice+junction+gene+sequences",
        "file": "splice.data",
        "format": "sequence",
        "columns": ["class", "instancename", *(f"Base{i}" for i in range(1, 61))],
    },
}
#: the documents of the tables whose archive ships none
WRITTEN = {
    "airfoil": "UCI Airfoil Self-Noise. No header. col0 frequency (Hz), col1 angle of attack "
    "(degrees), col2 chord length (m), col3 free-stream velocity (m/s), col4 suction side "
    "displacement thickness (m). col5 is the outcome: scaled sound pressure level (dB).\n",
    "energy": "UCI Energy Efficiency: simulated buildings. X1 relative compactness, X2 surface "
    "area, X3 wall area, X4 roof area, X5 overall height, X6 orientation, X7 glazing area, X8 "
    "glazing area distribution. Y1 heating load and Y2 cooling load are the outcomes.\n",
}
POINTS = {  # table -> its document
    "points_a": "1000 rows. x0, x1, x2, x3, x4 and x5 are measurements without a unit; y is a "
    "class, 0 or 1.\n",
    "points_b": "4000 rows. x0, x1, x2, x3, x4 and x5 are measurements without a unit; y is a "
    "class, 0 or 1.\n",
    "points_c": "1000 rows. x0, x1, x2 and x3 are measurements without a unit; y is a number.\n",
}


class TableError(Exception):
    """A public table that is missing or is not the frozen one."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@cache
def topics() -> list[dict[str, Any]]:
    return json.loads(TOPICS.read_text(encoding="utf-8"))["topics"]


def frozen() -> dict[str, tuple[str, str]]:
    """table -> (sha256 of its CSV, sha256 of its documentation). The spec sheet freezes the 45
    tables; ``eval/topics.json`` freezes the tables of the topics that left the 45."""
    found: dict[str, tuple[str, str]] = {}
    if SPEC.is_file():
        for row in json.loads(SPEC.read_text(encoding="utf-8"))["tables"]:
            found[row["table"]] = (row["sha256"], row["documentation_sha256"])
    if UNSEEN.is_file():
        for name, row in json.loads(UNSEEN.read_text(encoding="utf-8")).items():
            found[name] = (row["sha256"], row["documentation_sha256"])
    for t in topics():
        found.setdefault(t["table"], (t["sha256"], t["documentation_sha256"]))
    return found


def paths(name: str) -> tuple[Path, Path]:
    return PUBLIC / name / f"{name}.csv", PUBLIC / name / f"{name}.names"


def problem(name: str) -> str | None:
    """Why the cached table cannot be used, or None."""
    for path, want in zip(paths(name), frozen()[name], strict=True):
        if not path.is_file():
            return f"{path.name} is missing: run task bench -- fetch"
        if sha256(path.read_bytes()) != want:
            return f"{path.name} is not the frozen file"
    return None


def load(name: str) -> tuple[pd.DataFrame, str]:
    """The cells as written (text) and the official documentation."""
    if why := problem(name):
        raise TableError(why)
    table, document = paths(name)
    frame = pd.read_csv(table, dtype=str, keep_default_na=False)
    return frame, document.read_text(encoding="utf-8")


def fetch(copy_from: Path | None = None) -> list[str]:
    """Bring every table in, from an earlier cache when it holds the frozen files, else from the
    sources. Returns what is still wrong."""
    if copy_from is not None:
        for name in frozen():
            for path in paths(name):
                old = copy_from / name / path.name
                if not path.exists() and old.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(old, path)
    if any(problem(n) for n in frozen()):
        download_all()
    return [why for n in frozen() if (why := problem(n))]


def raw_index() -> dict[str, dict[str, Any]]:
    index = RAW / "index.json"
    return json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}


def download(url: str) -> bytes:
    """The file at ``url``: from the raw cache when it holds it, else downloaded and kept there
    with its sha256 and the date of the download."""
    index = raw_index()
    if (known := index.get(url)) and (RAW / known["file"]).is_file():
        data = (RAW / known["file"]).read_bytes()
        if sha256(data) == known["sha256"]:
            return data
    print(f"fetching {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=600) as response:
        data = response.read()
    digest = sha256(data)
    name = re.sub(r"[^A-Za-z0-9.]+", "_", url.split("://", 1)[-1])[-80:]
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{digest[:12]}_{name}").write_bytes(data)
    index[url] = {
        "file": f"{digest[:12]}_{name}",
        "sha256": digest,
        "bytes": len(data),
        "downloaded": datetime.date.today().isoformat(),
    }
    text = json.dumps(index, indent=1, sort_keys=True) + "\n"
    (RAW / "index.json").write_text(text, encoding="utf-8", newline="\n")
    return data


def unzip(data: bytes, folder: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(folder)


#: Pace's own file on StatLib; lib.stat.cmu.edu does not answer, so the Internet Archive's copy
STATLIB_HOUSES = (
    "https://web.archive.org/web/20240203003457id_/https://lib.stat.cmu.edu/datasets/houses.zip"
)


def california() -> pd.DataFrame:
    """California Housing as scikit-learn gives it, made from Pace's ``houses.zip`` on StatLib
    with scikit-learn's own steps (averages per household, value in units of 100,000)."""
    from sklearn.datasets._base import _convert_data_dataframe

    with zipfile.ZipFile(io.BytesIO(download(STATLIB_HOUSES))) as packed:
        text = packed.read("cadata.txt").decode("cp1252")
    # the header is prose; the data lines are nine numbers in exponent form
    lines = [x for x in text.splitlines() if re.fullmatch(r"(\s+-?\d\.\d+e[+-]\d+){9}\s*", x)]
    values = np.loadtxt(io.StringIO("\n".join(lines)))
    target, data = values[:, 0] / 100000.0, values[:, 1:].copy()
    data[:, 2] /= data[:, 5]  # rooms per household
    data[:, 3] /= data[:, 5]  # bedrooms per household
    data[:, 5] = data[:, 4] / data[:, 5]  # people per household
    names = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]
    names += ["Latitude", "Longitude"]
    frame, _, _ = _convert_data_dataframe(
        "fetch_california_housing", data, target, names, ["MedHouseVal"]
    )
    return frame


def zenodo_table(path: Path) -> pd.DataFrame:
    with np.load(path) as arrays:
        data, label = arrays["data"], arrays["label"]
    frame = pd.DataFrame(data, columns=[f"f{i}" for i in range(data.shape[1])])
    frame["target"] = label
    return frame


def points(name: str) -> pd.DataFrame:
    """The generated tables of the sixty topics, each from a fixed seed."""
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


def read_text_table(
    path: Path, separator: str, header: bool, names: list[str] | None = None
) -> pd.DataFrame:
    """The cells as written; a file without a header gets ``names``, else col0, col1, ..."""
    frame = pd.read_csv(
        path,
        sep=separator,
        header=0 if header else None,
        dtype=str,
        keep_default_na=False,
        skipinitialspace=True,
    )
    if not header:
        if names is not None and len(names) != frame.shape[1]:
            raise TableError(f"{path.name} has {frame.shape[1]} columns, {len(names)} names")
        frame.columns = names or [f"col{i}" for i in range(frame.shape[1])]
    return frame


def read_arff(data: bytes) -> pd.DataFrame:
    """A dense ARFF file: the names of ``@attribute``, then the rows after ``@data``. ARFF quotes a
    value with ' or with "; the rows are read with ', and a cell wholly in " loses its quotes."""
    names = []
    stream = io.BytesIO(data)  # read in place: a decoded copy of a large file would not fit
    for line in iter(stream.readline, b""):
        text = line.decode("utf-8", errors="replace").strip()
        if found := re.match(r"""@attribute\s+('[^']*'|"[^"]*"|\S+)""", text, re.IGNORECASE):
            names.append(found[1].strip("'\""))
        elif text.lower().startswith("@data"):
            break
    frame = pd.read_csv(
        stream,
        header=None,
        names=names,
        quotechar="'",
        comment="%",
        dtype=str,
        keep_default_na=False,
    )
    for column in frame.columns:
        cells = frame[column]
        quoted = cells.str.len().ge(2) & cells.str.startswith('"') & cells.str.endswith('"')
        if quoted.any():
            frame[column] = cells.where(~quoted, cells.str[1:-1].str.replace('\\"', '"'))
    return frame


def save(name: str, frame: pd.DataFrame, document: str) -> None:
    folder = PUBLIC / name
    folder.mkdir(parents=True, exist_ok=True)
    data = frame.to_csv(index=False, lineterminator="\n")
    (folder / f"{name}.csv").write_bytes(data.encode())
    (folder / f"{name}.names").write_bytes(document.replace("\r\n", "\n").encode())


def download_all() -> None:
    def found(folder: Path, name: str) -> Path:
        return next(folder.rglob(name))

    def text(path: Path) -> str:
        return path.read_text(encoding="utf-8-sig", errors="replace")

    def archive(spot: str, work: Path) -> Path:
        folder = work / spot.split("/")[0]
        unzip(download(UCI.format(spot)), folder)
        return folder

    pages = json.loads(UCI_PAGES.read_text(encoding="utf-8"))

    def page(spot: str) -> dict[str, Any]:
        return pages[spot.split("/")[0]]

    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        for name, (spot, file, separator, header, document) in UCI_SETS.items():
            folder = archive(spot, work)
            names = UCI_COLUMNS.get(name)
            frame = read_text_table(found(folder, file), separator, header, names)
            if names is None:
                written = text(found(folder, document)) if document else WRITTEN[name]
            else:  # the archive's document, then the UCI page, which names the columns
                own = text(found(folder, document)) + "\n\n" if document else ""
                written = own + uci_document(page(spot))
            save(name, frame, written)

        folder = archive("222/bank+marketing", work)
        unzip((folder / "bank-additional.zip").read_bytes(), folder / "extra")
        frame = read_text_table(found(folder, "bank-additional-full.csv"), ";", True)
        save("uci_bank", frame, text(found(folder, "bank-additional-names.txt")))

        folder = archive("186/wine+quality", work)
        parts = [
            read_text_table(found(folder, f"winequality-{c}.csv"), ";", True).assign(wine_type=c)
            for c in ("red", "white")
        ]
        save("wine_quality", pd.concat(parts), text(found(folder, "winequality.names")))

        # the columns take the names of the UCI page's variables table, which is the document:
        # each workbook header starts with the page's name and adds the unit
        folder = archive("165/concrete+compressive+strength", work)
        frame = pd.read_excel(found(folder, "Concrete_Data.xls"))
        names = [v["name"] for v in page("165")["variables"]]
        if len(names) != frame.shape[1] or not all(
            str(c).startswith(n) for c, n in zip(frame.columns, names, strict=True)
        ):
            raise TableError(f"Concrete_Data.xls columns {list(frame.columns)} are not {names}")
        frame.columns = names
        save("concrete", frame, uci_document(page("165")))

        folder = archive("242/energy+efficiency", work)
        frame = pd.read_excel(found(folder, "ENB2012_data.xlsx"))
        frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="all")
        save("energy", frame, WRITTEN["energy"])

        descriptions = resources.files("sklearn.datasets.descr")
        save(
            "diabetes",
            load_diabetes(as_frame=True, scaled=False).frame,
            (descriptions / "diabetes.rst").read_text(encoding="utf-8"),
        )
        save(
            "california",
            california(),
            (descriptions / "california_housing.rst").read_text(encoding="utf-8"),
        )

        unzipped = work / "zenodo"
        with tarfile.open(fileobj=io.BytesIO(download(ZENODO))) as zenodo:
            zenodo.extractall(unzipped, filter="data")
        readme = text(found(unzipped, "README.rst"))
        for name, number in IMBLEARN.items():
            save(name, zenodo_table(found(unzipped, f"x{number}data.npz")), readme)

    download_uci(list(UCI_NEW))
    download_openml([*OPENML_SETS, *UNSEEN_SETS])
    for name, document in POINTS.items():
        save(name, points(name), document)


def openml_dropped(name: str, described: dict[str, Any]) -> list[str]:
    """The columns left out of an OpenML table: those OpenML marks ignore, and OPENML_DROP."""
    ignored = described.get("ignore_attribute") or []
    ignored = [ignored] if isinstance(ignored, str) else ignored
    return [*ignored, *OPENML_DROP.get(name, [])]


def download_openml(names: list[str]) -> None:
    """The OpenML tables named, one after the other, with OpenML's description as document."""
    for name in names:
        described = json.loads(download(OPENML.format((OPENML_SETS | UNSEEN_SETS)[name])))
        described = described["data_set_description"]
        frame = read_arff(download(described["url"]))
        frame = frame.drop(columns=openml_dropped(name, described))
        save(name, *openml_named(name, frame, described["description"]))


def openml_named(name: str, frame: pd.DataFrame, document: str) -> tuple[pd.DataFrame, str]:
    """An OpenML table with the column names its description gives, and its document: the
    description, then what names the columns it leaves unnamed (the UCI page it was copied
    from, the data dictionary it sends to, or a run of names it gives written out)."""
    if renamed := OPENML_NAMES.get(name):
        if renamed["says"] not in document:
            raise TableError(f"{name}: the description no longer says {renamed['says']!r}")
        frame = frame.rename(columns=renamed["names"])
    if number := OPENML_UCI_PAGE.get(name):
        pages = json.loads(UCI_PAGES.read_text(encoding="utf-8"))
        document += "\n\nThe UCI page this table was copied from:\n\n"
        document += uci_document(pages[str(number)])
    if name == "nyc_taxi_green_dec_2016":
        document += "\n\nThe TLC data dictionary the description sends to, " + TLC_GREEN
        document += " (the text of the PDF):\n\n" + pdf_text(download(TLC_GREEN))
    if run := OPENML_RUNS.get(name):
        if run[0] not in document:
            raise TableError(f"{name}: the description no longer says {run[0]!r}")
        document += "\n\n" + run[1] + "\n"
    return frame, document


def pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    pages = PdfReader(io.BytesIO(data)).pages
    return "\n".join(p.extract_text() for p in pages).replace("\ufffd", "'") + "\n"


def uci_files(name: str) -> list[str]:
    """The URLs a new UCI table is read from."""
    about = UCI_NEW[name]
    if "archive" not in about:
        return [f"https://archive.ics.uci.edu/static/public/{about['id']}/data.csv"]
    return [UCI.format(f"{about['id']}/{about['archive']}")]


def uci_table(name: str) -> pd.DataFrame:
    """A new UCI table, its cells as written in the file UCI ships."""
    about = UCI_NEW[name]
    data = download(uci_files(name)[0])
    parts = [data]
    if "archive" in about:
        with zipfile.ZipFile(io.BytesIO(data)) as packed:
            if "inner" in about:
                packed = zipfile.ZipFile(io.BytesIO(packed.read(about["inner"])))
            pattern = re.compile(re.escape(about["file"]).replace(r"\*", "[^/]*") + "$")
            members = sorted(m for m in packed.namelist() if pattern.search(m))
            parts = [packed.read(m) for m in members]
    frames = [read_part(about, part) for part in parts]
    frame = pd.concat(frames, ignore_index=True)
    if about.get("drop"):
        frame.columns = ["" if c.startswith("Unnamed: ") else c for c in frame.columns]
        frame = frame.drop(columns=about["drop"])
    return frame


def read_part(about: dict[str, Any], part: bytes) -> pd.DataFrame:
    """One file of a new UCI table, its cells as written."""
    form = about.get("format", "csv")
    if form == "arff":
        return read_arff(part)
    if form == "excel":
        return pd.read_excel(io.BytesIO(part), dtype=str, keep_default_na=False)
    frame = pd.read_csv(
        io.BytesIO(part),
        sep=about.get("separator", ","),
        header=None if form == "sequence" else "infer",
        dtype=str,
        keep_default_na=False,
        skipinitialspace=form == "sequence",
        encoding=about.get("encoding", "utf-8-sig"),
    )
    if form == "sequence":  # the last field holds the sequence, one letter a base
        bases = frame.pop(frame.columns[-1]).str.strip()
        width = len(about["columns"]) - frame.shape[1]
        if not bases.str.len().eq(width).all():
            raise TableError(f"a sequence of {about['file']} is not {width} bases long")
        letters = pd.DataFrame(bases.map(list).tolist(), index=frame.index)
        frame = pd.concat([frame, letters], axis=1)
        frame.columns = about["columns"]
    return frame


def uci_document(page: dict[str, Any]) -> str:
    """The UCI page of a table as text: what a person reads there before downloading it."""
    info = page.get("additional_info") or {}
    lines = [page["name"].strip(), "", f"Source: {page['repository_url']}"]
    if page.get("dataset_doi"):
        lines.append(f"DOI: {page['dataset_doi']}")
    lines.append(f"Rows: {page.get('num_instances')}")
    for title, text in (
        ("Summary", page.get("abstract")),
        ("Dataset information", info.get("summary")),
        ("What a row is", info.get("instances_represent")),
        ("Preprocessing", info.get("preprocessing_description")),
        ("Variable information", info.get("variable_info")),
        ("Sensitive data", info.get("sensitive_data")),
    ):
        if text and text.strip():
            lines += ["", f"{title}:", text.strip()]
    lines += ["", "Variables (name | role | type | description | units | missing values):"]
    for v in page.get("variables") or []:
        cells = [v.get(k) or "" for k in ("name", "role", "type", "description", "units")]
        cells.append(v.get("missing_values") or "")
        lines.append(" | ".join(str(c).strip() for c in cells))
    return "\n".join(lines) + "\n"


def download_uci(names: list[str]) -> None:
    """The new UCI tables named, each with its UCI page as document."""
    pages = json.loads(UCI_PAGES.read_text(encoding="utf-8"))
    for name in names:
        save(name, uci_table(name), uci_document(pages[str(UCI_NEW[name]["id"])]))

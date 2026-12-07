"""The development and official sets: build, split, seal, and check against the recorded hash.

Layout under ``.cache/bench/value/<set>/``::

    arm/<dataset>/data.csv          the part an arm gets (the rest is held out)
    arm/<dataset>/documentation.md  the official documentation
    arm/<dataset>/task.json         outcome and task; the simulated researcher's facts as text
    sealed/manifest.json            every file's sha256 and every dataset's answers
    sealed/<dataset>/holdout.csv    the held-out rows, outcome included
    sealed/<dataset>/clean.csv      the clean table (synthetic sets)
    sealed/<dataset>/ledger.csv     the planted errors (synthetic sets)

An arm only ever gets ``arm/<dataset>``; ``locked`` refuses any read under ``sealed`` once the
harness has loaded what it needs. The set's hash is the sha256 of ``sealed/manifest.json``.

The real datasets of the official set are drawn, not picked: ``draw`` reads the candidate pool
and its rules (``POOL_FILE``), measures each candidate at its source (rows, columns, licence),
leaves out the small and the unlicensed, and draws two per group with the hash of the rules as
seed. The draw and what was measured are in the manifest."""

from __future__ import annotations

import functools
import hashlib
import io
import json
import random
import re
import tarfile
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from logos_eval.s1 import fetch
from logos_eval.s1.key import ROOT, BenchError
from logos_eval.value_bench import synth

CACHE = ROOT / ".cache" / "bench" / "value"
BENCHMARKS = ROOT / "eval" / "BENCHMARKS.md"
HOLDOUT_SHARE = 0.3
OFFICIAL_LINE = "- official set sha256:"
PREREG_LINE = "- preregistration sha256:"
UNSEALED = "not sealed"

#: (name, seed, rows, task, real patterns); the two sets with 0 are the pure-noise sets
DEV = [
    ("dev_renewal", 101, 1500, "classification", 1),
    ("dev_value", 102, 1500, "regression", 2),
    ("dev_noise", 103, 1500, "classification", 0),
]
OFFICIAL_SYNTHETIC = [
    ("syn_renewal_a", 9001, 3000, "classification", 1),
    ("syn_renewal_b", 9002, 2500, "classification", 2),
    ("syn_value_a", 9003, 3000, "regression", 1),
    ("syn_value_b", 9004, 2000, "regression", 2),
    ("syn_noise_a", 9005, 2500, "classification", 0),
    ("syn_noise_b", 9006, 2500, "regression", 0),
]
#: Sizes of real datasets for the cost projection of ``run.estimate``: still empty.
OFFICIAL_REAL: list[dict[str, Any]] = []

#: the candidate pool and the rules of the draw, outside the repository
POOL_FILE = Path.home() / "specs" / "logos" / "official_real.json"
#: where each candidate of the pool is: an address, never a size or a licence
SOURCES: dict[str, tuple[str, Any]] = {
    "UCI Adult Income": ("uci", 2),
    "UCI Airfoil Self-Noise": ("uci", 291),
    "UCI Energy Efficiency": ("uci", 242),
    "UCI German Credit": ("uci", 144),
    "UCI Mushroom": ("uci", 73),
    "UCI Wine Quality": ("uci", 186),
    "OpenML Electricity": ("openml", 151),
    "ULB Credit Card Fraud": ("openml", 1597),
    "imblearn Optical Digits": ("imblearn", "Optical Digits"),
    "imblearn Pen Digits": ("imblearn", "Pen Digits"),
    "imblearn Satimage": ("imblearn", "SatImage"),
    "imblearn Spectrometer": ("imblearn", "Spectrometer"),
}
GROUPS = {"C": "classification", "R": "regression", "I": "classification"}
PER_GROUP = 2
MIN_ROWS = 500
#: licences, as the sources write them, that let the data be used and the result published
LICENCES = {"public", "public domain", "cc0", "cc by 4.0", "cc by-sa 4.0", "odc-odbl", "odbl"}


@functools.cache
def _download(url: str) -> bytes:
    return fetch.download(url)


def _uci(number: int) -> tuple[dict[str, Any], pd.DataFrame]:
    """(what the UCI API says, its data file without the id columns)."""
    url = f"https://archive.ics.uci.edu/api/dataset?id={number}"
    about = json.loads(_download(url))["data"]
    frame = pd.read_csv(io.BytesIO(_download(about["data_url"])))
    ids = [v["name"] for v in about["variables"] if v["role"] == "ID"]
    return about, frame.drop(columns=ids, errors="ignore")


def _imblearn(name: str) -> tuple[str, pd.DataFrame]:
    """(the README, the table) of one dataset of the imbalanced-learn archive on Zenodo; the
    README's own table says which file holds it."""
    with tarfile.open(fileobj=io.BytesIO(_download(fetch.ZENODO))) as archive:
        readme = archive.extractfile("README.rst").read().decode("utf-8")  # type: ignore[union-attr]
        found = re.search(rf"^\|(\d+)\s*\|{re.escape(name)}\s*\|", readme, re.M)
        if not found:
            raise BenchError(f"the imbalanced-learn README names no {name}")
        member = archive.extractfile(f"x{found[1]}data.npz")
        with np.load(io.BytesIO(member.read())) as arrays:  # type: ignore[union-attr]
            data, label = arrays["data"], arrays["label"]
    frame = pd.DataFrame(data, columns=[f"f{i}" for i in range(data.shape[1])])
    frame["target"] = np.ravel(label)
    return readme, frame


def measure(name: str) -> dict[str, Any]:
    """Rows, columns and licence of a candidate, read from its source."""
    kind, key = SOURCES[name]
    if kind == "openml":
        import openml

        found = openml.datasets.get_dataset(key, download_data=False, download_qualities=True)
        rows = found.qualities["NumberOfInstances"]
        columns = found.qualities["NumberOfFeatures"]
        licence, where = found.licence, f"openml:{key}"
    elif kind == "uci":
        about, frame = _uci(key)
        page = _download(about["repository_url"]).decode("utf-8", "replace")
        said = re.search(r"licensed under a\s*<a[^>]*>[^<]*</a>\s*\(([^)]+)\)", page)
        rows, columns = frame.shape
        licence, where = said[1] if said else None, f"uci:{key}"
    else:
        record = json.loads(_download("https://zenodo.org/api/records/61452"))
        rows, columns = _imblearn(key)[1].shape
        licence = (record["metadata"].get("license") or {}).get("id")
        where = f"zenodo:61452:{key}"
    return {"rows": int(rows), "columns": int(columns), "licence": licence or "", "from": where}


def table_of(name: str) -> tuple[pd.DataFrame, list[str], str]:
    """(the table, the target columns its source names, its documentation)."""
    kind, key = SOURCES[name]
    if kind == "openml":
        import openml

        found = openml.datasets.get_dataset(key, download_data=True)
        frame, *_ = found.get_data(dataset_format="dataframe")
        targets = (found.default_target_attribute or "").split(",")
        return frame, [t for t in targets if t], found.description or ""
    if kind == "uci":
        about, frame = _uci(key)
        extra = about.get("additional_info") or {}
        parts = [about.get("abstract"), extra.get("summary"), extra.get("variable_info")]
        parts += [
            f"{v['name']}: {v['description']}" for v in about["variables"] if v.get("description")
        ]
        return frame, list(about["target_col"]), "\n\n".join(p for p in parts if p)
    readme, frame = _imblearn(key)
    return frame, ["target"], readme


def draw(pool: Path | None = None) -> dict[str, Any]:
    """Measure every candidate, filter by the rules and draw ``PER_GROUP`` per group, in the
    order C, R, I, from the sorted names, seeded by the hash of the rules; a dataset drawn once
    is not drawn again."""
    pool = pool or POOL_FILE
    if not pool.is_file():
        raise BenchError(f"no candidate pool of real datasets at {pool}")
    given = json.loads(pool.read_text(encoding="utf-8"))
    names = sorted({n for group in given["pool"].values() for n in group})
    if unknown := [n for n in names if n not in SOURCES]:
        raise BenchError(f"no source for {', '.join(unknown)}: add it to value_bench/sets.py")
    measured = {n: measure(n) for n in names}
    excluded = {}
    for name, found in measured.items():
        if found["rows"] < MIN_ROWS:
            excluded[name] = f"{found['rows']} rows, fewer than {MIN_ROWS}"
        elif found["licence"].strip().lower() not in LICENCES:
            excluded[name] = f"licence {found['licence']!r}"
    digest = sha256_bytes(given["rules"].encode())
    rng = random.Random(int(digest, 16))
    picked: dict[str, list[str]] = {}
    used: set[str] = set(excluded)
    for group in GROUPS:
        candidates = sorted(n for n in given["pool"][group] if n not in used)
        if len(candidates) < PER_GROUP:
            raise BenchError(f"group {group} has {len(candidates)} eligible candidates")
        picked[group] = rng.sample(candidates, PER_GROUP)
        used |= set(picked[group])
    return {
        "rules": given["rules"],
        "rules_sha256": digest,
        "measured": measured,
        "excluded": excluded,
        "picked": picked,
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def verify_script(dataset: str, script: list, documents: dict[str, str]) -> None:
    """Refuse a script with a sentence its document does not hold word for word."""
    for _, name, quote in script:
        if _plain(quote) not in _plain(documents.get(name, "")):
            raise BenchError(f"{dataset}: {name} does not say: {quote}")


def facts(script: list) -> str:
    """The whole script as text, for an arm that cannot ask."""
    return "\n".join(f'- {name}: "{quote}"' for _, name, quote in script)


def split(frame: pd.DataFrame, structure: dict[str, str], seed: int) -> tuple[pd.Index, pd.Index]:
    """(rows the arms get, held-out rows), by the structure of the data: the last 30% in
    order of a time column, whole groups of a repeated unit, else 30% at random."""
    kind = structure.get("kind", "random")
    if kind == "order":
        ordered = frame.sort_values(structure["column"], kind="stable").index
        cut = int(round(len(ordered) * (1 - HOLDOUT_SHARE)))
        return ordered[:cut], ordered[cut:]
    if kind == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_SHARE, random_state=seed)
        kept, held = next(splitter.split(frame, groups=frame[structure["column"]]))
        return frame.index[kept], frame.index[held]
    kept, held = train_test_split(frame.index, test_size=HOLDOUT_SHARE, random_state=seed)
    return pd.Index(sorted(kept)), pd.Index(sorted(held))


def _write_dataset(
    root: Path,
    name: str,
    dirty: pd.DataFrame,
    seed: int,
    task: dict[str, Any],
    documentation: str,
    script: list,
    answers: dict[str, Any],
    structure: dict[str, str],
    sealed_extra: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    verify_script(name, script, {synth.DOCUMENT: documentation})
    kept, held = split(dirty, structure, seed)
    arm, sealed = root / "arm" / name, root / "sealed" / name
    write_csv(dirty.loc[kept], arm / "data.csv")
    (arm / synth.DOCUMENT).write_bytes(documentation.encode("utf-8"))
    task_text = json.dumps({**task, "facts": facts(script)}, indent=2, sort_keys=True)
    (arm / "task.json").write_bytes(task_text.encode("utf-8"))
    write_csv(dirty.loc[held], sealed / "holdout.csv")
    for file, frame in sealed_extra.items():
        write_csv(frame, sealed / file)
    files = sorted([*arm.iterdir(), *sealed.iterdir()])
    return {
        **answers,
        "structure": structure,
        "rows": len(dirty),
        "columns": dirty.shape[1],
        "script": [list(s) for s in script],
        "script_sha256": sha256_bytes(json.dumps(script).encode()),
        "files": {f.relative_to(root).as_posix(): sha256_file(f) for f in files},
    }


def build(name: str, out: Path = CACHE) -> tuple[Path, str]:
    """Build one set into ``out/<name>`` and return (its folder, its hash)."""
    drawn = None
    if name == "dev":
        synthetic = DEV
    elif name == "official":
        synthetic, drawn = OFFICIAL_SYNTHETIC, draw()
    else:
        raise BenchError(f"unknown set {name!r}")
    root = out / name
    datasets: dict[str, Any] = {}
    variant = synth.official_variant(drawn["rules_sha256"]) if drawn else synth.DEV_VARIANT
    for ds, seed, rows, task, patterns in synthetic:
        made = synth.generate(ds, seed, rows, task, patterns, variant)
        datasets[ds] = _write_dataset(
            root,
            ds,
            made.dirty,
            seed,
            {"outcome": synth.OUTCOME, "task": task},
            made.documentation,
            made.script,
            {**made.answers, "synthetic": True},
            {"kind": "random"},
            {"clean.csv": made.clean, "ledger.csv": made.ledger},
        )
    content: dict[str, Any] = {"set": name, "datasets": datasets}
    if drawn:
        content["draw"] = drawn
        content["variant"] = asdict(variant)
        for group, names in drawn["picked"].items():
            for real in names:
                slug = re.sub(r"\W+", "_", real.lower())
                datasets[slug] = _real(root, slug, real, GROUPS[group])
    manifest = json.dumps(content, indent=2, sort_keys=True)
    path = root / "sealed" / "manifest.json"
    path.write_bytes(manifest.encode("utf-8"))
    digest = sha256_file(path)
    if name == "official":
        seal_official(digest)
    return root, digest


def _real(root: Path, slug: str, name: str, task: str) -> dict[str, Any]:
    """A drawn dataset, stored outside the repository; its files' hashes go in the manifest.
    The simulated researcher knows no sentence about it, and no column is named post-event."""
    frame, targets, documentation = table_of(name)
    if len(targets) != 1:
        raise BenchError(f"{name}: its source names the targets {targets}; the procedure takes one")
    outcome = targets[0]
    frame = frame.reset_index(drop=True)
    if task == "classification":
        levels = sorted(frame[outcome].dropna().astype(str).unique())
        if len(levels) != 2:
            raise BenchError(
                f"{name}: {outcome} has {len(levels)} classes; the locked procedure scores two"
            )
        # which class is 1 does not move the AUC
        frame[outcome] = (frame[outcome].astype(str) == levels[1]).astype(int)
    frame.insert(0, "_row", range(len(frame)))
    return _write_dataset(
        root,
        slug,
        frame,
        0,
        {"outcome": outcome, "task": task},
        documentation,
        [],
        {
            "task": task,
            "outcome": outcome,
            "post_event": [],
            "patterns": [],
            "neutral": [],
            "synthetic": False,
        },
        {"kind": "random"},
        {},
    )


def recorded(line: str, text: str | None = None) -> str:
    """The value ``BENCHMARKS.md`` records on the line that starts with ``line``."""
    text = BENCHMARKS.read_text(encoding="utf-8") if text is None else text
    found = re.search(re.escape(line) + r" `([^`]*)`", text)
    if not found:
        raise BenchError(f"{BENCHMARKS} has no line {line!r}")
    return found[1]


def seal_official(digest: str) -> None:
    """Record the official set's hash once; refuse a rebuild that differs from it."""
    text = BENCHMARKS.read_text(encoding="utf-8")
    sealed = recorded(OFFICIAL_LINE, text)
    if sealed == UNSEALED:
        BENCHMARKS.write_text(
            text.replace(f"{OFFICIAL_LINE} `{UNSEALED}`", f"{OFFICIAL_LINE} `{digest}`"),
            encoding="utf-8",
        )
    elif sealed != digest:
        raise BenchError(f"the official set has sha256 {digest}; BENCHMARKS.md sealed {sealed}")


def load(name: str, out: Path = CACHE) -> tuple[Path, dict[str, Any], str]:
    """(folder, manifest, hash) of a built set; the official one only as sealed, and only when
    every file is still the one the manifest names."""
    root = out / name
    path = root / "sealed" / "manifest.json"
    if not path.is_file():
        raise BenchError(f"{path}: build the set first (task bench:value -- build-{name})")
    digest = sha256_file(path)
    if name == "official" and recorded(OFFICIAL_LINE) != digest:
        raise BenchError(f"the official set has sha256 {digest}; BENCHMARKS.md sealed another")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for ds, spec in manifest["datasets"].items():
        for file, expected in spec["files"].items():
            if sha256_file(root / file) != expected:
                raise BenchError(f"{ds}: {file} changed since the set was built")
        documents = {synth.DOCUMENT: (root / "arm" / ds / synth.DOCUMENT).read_text("utf-8")}
        verify_script(ds, [tuple(s) for s in spec["script"]], documents)
    return root, manifest, digest

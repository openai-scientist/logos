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
harness has loaded what it needs. The set's hash is the sha256 of ``sealed/manifest.json``."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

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
#: The six real datasets of section 4 (OpenML or UCI), one dict each: name, source ("openml"),
#: id, target, task, post_event (known columns measured after the event), structure (see
#: ``split``), and the script of the simulated researcher. Not chosen yet: the user picks them
#: before the official set is sealed, and ``build-official`` refuses until there are six.
OFFICIAL_REAL: list[dict[str, Any]] = []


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
    if name == "dev":
        synthetic, real = DEV, []
    elif name == "official":
        synthetic, real = OFFICIAL_SYNTHETIC, OFFICIAL_REAL
        if len(real) != 6:
            raise BenchError(
                f"the official set needs 6 real datasets; {len(real)} chosen in "
                "value_bench/sets.py OFFICIAL_REAL (the user picks them before the seal)"
            )
    else:
        raise BenchError(f"unknown set {name!r}")
    root = out / name
    datasets: dict[str, Any] = {}
    for ds, seed, rows, task, patterns in synthetic:
        made = synth.generate(ds, seed, rows, task, patterns)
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
    for spec in real:  # pragma: no cover - runs once the real datasets are chosen
        datasets[spec["name"]] = _real(root, spec)
    manifest = json.dumps({"set": name, "datasets": datasets}, indent=2, sort_keys=True)
    path = root / "sealed" / "manifest.json"
    path.write_bytes(manifest.encode("utf-8"))
    digest = sha256_file(path)
    if name == "official":
        seal_official(digest)
    return root, digest


def _real(root: Path, spec: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover
    """A real dataset from OpenML, stored outside the repository; its hash goes in the manifest."""
    import openml

    found = openml.datasets.get_dataset(spec["id"], download_data=True)
    frame, *_ = found.get_data(dataset_format="dataframe")
    frame = frame.reset_index(drop=True)
    frame.insert(0, "_row", range(len(frame)))
    task = "classification" if spec["task"] == "classification" else "regression"
    return _write_dataset(
        root,
        spec["name"],
        frame,
        spec.get("seed", 0),
        {"outcome": spec["target"], "task": task},
        found.description or "",
        spec["script"],
        {
            "task": task,
            "outcome": spec["target"],
            "post_event": spec.get("post_event", []),
            "patterns": [],
            "neutral": [],
            "synthetic": False,
        },
        spec.get("structure", {"kind": "random"}),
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

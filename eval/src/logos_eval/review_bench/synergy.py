"""SYNERGY: 26 systematic reviews with every candidate record labelled included or not by the
review's authors (De Bruin et al. 2023, CC0 1.0). Read through the dataset's own DOI on
DataverseNL (``10.34894/HE6NAQ``): its file API serves, per review, ``labels.csv`` (OpenAlex id,
DOI, PubMed id, label), ``metadata.json``, ``metadata_publication.json`` (the OpenAlex record of the
review itself) and ``works_*.zip`` (the OpenAlex records of the candidates, with their abstracts).
Files are downloaded once into the cache folder; nothing is written into the repository.

A task is one review's question and a pool of records: every included record and a seeded random
sample of the excluded ones, so the pool's prevalence is far above the review's own.
"""

from __future__ import annotations

import csv
import io
import json
import random
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

DOI = "10.34894/HE6NAQ"
SERVER = "https://dataverse.nl"
CACHE = Path(__file__).resolve().parents[4] / ".cache" / "bench" / "review" / "synergy"
_FILES = ("labels.csv", "metadata.json", "metadata_publication.json")


class SynergyError(RuntimeError):
    pass


def _get(url: str) -> bytes:
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        response = client.get(url)
    if response.status_code != 200:
        raise SynergyError(f"{url}: HTTP {response.status_code}")
    return response.content


def _cached(path: Path, url: str) -> bytes:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        part.write_bytes(_get(url))
        part.replace(path)
    return path.read_bytes()


def index(cache: Path = CACHE) -> dict[str, Any]:
    """The dataset's version, licence and the file ids of each review, from DataverseNL."""
    url = f"{SERVER}/api/datasets/:persistentId/?persistentId=doi:{DOI}"
    raw = json.loads(_cached(cache / "dataset.json", url))
    latest = raw["data"]["latestVersion"]
    reviews: dict[str, dict[str, int]] = {}
    for entry in latest["files"]:
        folder = (entry.get("directoryLabel") or "").rsplit("/", 1)[-1]
        if folder:
            reviews.setdefault(folder, {})[entry["dataFile"]["filename"]] = entry["dataFile"]["id"]
    return {
        "doi": DOI,
        "version": f"{latest['versionNumber']}.{latest['versionMinorNumber']}",
        "released": latest.get("releaseTime"),
        "licence": (latest.get("license") or {}).get("name"),
        "reviews": reviews,
    }


def _file(idx: dict[str, Any], key: str, name: str, cache: Path) -> bytes:
    file_id = idx["reviews"][key][name]
    return _cached(cache / key / name, f"{SERVER}/api/access/datafile/{file_id}")


def labels(idx: dict[str, Any], key: str, cache: Path = CACHE) -> dict[str, bool]:
    """OpenAlex work id (``W...``) -> included by the review's authors."""
    text = _file(idx, key, "labels.csv", cache).decode("utf-8")
    out: dict[str, bool] = {}
    for row in csv.DictReader(io.StringIO(text)):
        work = (row.get("openalex_id") or "").rsplit("/", 1)[-1]
        if work:
            out[work] = row["label_included"].strip() == "1"
    return out


def abstract_of(inverted: dict[str, list[int]] | None) -> str:
    """The abstract text from OpenAlex's inverted index (word -> positions)."""
    if not inverted:
        return ""
    words = sorted((p, w) for w, positions in inverted.items() for p in positions)
    return " ".join(w for _, w in words)


def review_of(idx: dict[str, Any], key: str, cache: Path = CACHE) -> dict[str, Any]:
    """The review's own title, DOI and abstract, from its OpenAlex record in the dataset."""
    meta = json.loads(_file(idx, key, "metadata.json", cache))
    work = json.loads(_file(idx, key, "metadata_publication.json", cache))
    return {
        "key": key,
        "title": work.get("title") or work.get("display_name") or key,
        "doi": meta.get("publication", {}).get("doi", ""),
        "abstract": abstract_of(work.get("abstract_inverted_index")),
        "records": meta.get("data", {}).get("n_records"),
        "included": meta.get("data", {}).get("n_records_included"),
    }


def works(idx: dict[str, Any], key: str, wanted: set[str], cache: Path = CACHE) -> dict[str, dict]:
    """The OpenAlex records of ``wanted`` (work ids), read from the review's zip files."""
    found: dict[str, dict] = {}
    for name in sorted(n for n in idx["reviews"][key] if n.startswith("works_")):
        _file(idx, key, name, cache)
        with zipfile.ZipFile(cache / key / name) as archive:
            for member in archive.namelist():
                for work in json.loads(archive.read(member)):
                    wid = (work.get("id") or "").rsplit("/", 1)[-1]
                    if wid in wanted:
                        found[wid] = work
    return found


@dataclass
class Task:
    key: str
    seed: int
    review: dict[str, Any]
    #: (work id, included) in the order the pool is stored and screened.
    pool: list[tuple[str, bool]]
    #: Sampled ids with no OpenAlex record in the dataset, left out of the pool.
    missing: list[str]
    records: list[dict[str, Any]]

    @property
    def included(self) -> int:
        return sum(1 for _, inc in self.pool if inc)

    def summary(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("records")
        data["pool_size"] = len(self.pool)
        data["pool_included"] = self.included
        return data


def eligible(idx: dict[str, Any], pool: int, cache: Path = CACHE) -> list[str]:
    """Reviews whose included records fill at most half a pool of ``pool`` records."""
    keys = []
    for key in sorted(idx["reviews"]):
        meta = json.loads(_file(idx, key, "metadata.json", cache))
        if (meta.get("data", {}).get("n_records_included") or pool) * 2 <= pool:
            keys.append(key)
    return keys


def build_task(idx: dict[str, Any], key: str, pool: int, seed: int, cache: Path = CACHE) -> Task:
    """Every included record and a seeded random sample of excluded ones, ``pool`` in all,
    shuffled by the same seed so the included ones are not screened in a block."""
    rng = random.Random(f"{key}:{seed}")
    labelled = labels(idx, key, cache)
    included = sorted(w for w, inc in labelled.items() if inc)
    excluded = sorted(w for w, inc in labelled.items() if not inc)
    if len(included) >= pool:
        raise SynergyError(f"{key} has {len(included)} included records, a pool of {pool} is short")
    sample = [*included, *rng.sample(excluded, min(pool - len(included), len(excluded)))]
    rng.shuffle(sample)
    found = works(idx, key, set(sample), cache)
    records = []
    for wid in sample:
        work = found.get(wid)
        if work is None:
            continue
        records.append(
            {
                "record_id": wid,
                "title": work.get("title") or work.get("display_name") or "",
                "abstract": abstract_of(work.get("abstract_inverted_index")),
                "year": work.get("publication_year") or 0,
                "doi": (work.get("doi") or "").removeprefix("https://doi.org/"),
                "is_retracted": bool(work.get("is_retracted")),
                "found_in_round": 1,
            }
        )
    return Task(
        key=key,
        seed=seed,
        review=review_of(idx, key, cache),
        pool=[(r["record_id"], labelled[r["record_id"]]) for r in records],
        missing=[w for w in sample if w not in found],
        records=records,
    )

"""The research package: what the four Workspaces made, by hash, in one folder a reader can check.

Every product is named by the hash it was handed on with (the data version's, the question
handoff's, each locked Protocol's, each frozen result's), never copied from where it lives now:
a product changed since is shown as stale, not silently replaced. The data version is named by
its hash, as a preregistration of secondary data names it (Van den Akker et al. 2021), and its
whole table is in the package (``TABLE``), a file too large to hold in memory with the others.

The folder is an RO-Crate (Soiland-Reyes et al. 2022): ``ro-crate-metadata.json`` lists each file
with its sha256, and each run of Execution is a ``CreateAction`` with what it read (the data
version, the Protocol), what ran it (the harness, the scorer, the run function) and what it made
(the result), as the Process Run Crate profile writes it (Leo et al. 2024). The report follows the
order of a Registered Report (Chambers & Tzavella 2022): what was planned before the results,
then the results, then the deviations, each beside the plan it departs from."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

Stage = Literal["data", "question", "design", "execution"]
STAGES: tuple[Stage, ...] = ("data", "question", "design", "execution")
CRATE = "https://w3id.org/ro/crate/1.1"
PROCESS_RUN = "https://w3id.org/ro/wfrun/process/0.5"
#: the cleaned table the plan was locked on, every row and column
TABLE = "data/clean.parquet"
MEDIA = {".md": "text/markdown", ".parquet": "application/vnd.apache.parquet"}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Product(_Frozen):
    """One product of a Workspace as it was handed on: its stage, kind, title and hash, and where
    it lives (object id, version, Workspace and Run) so a reader can find it."""

    stage: Stage
    kind: str
    title: str
    sha256: str
    ref: dict[str, Any] = {}
    #: the hash it has now, when it was read again; differs when it changed since
    current_sha256: str | None = None

    @property
    def stale(self) -> bool:
        return self.current_sha256 is not None and self.current_sha256 != self.sha256


class Action(_Frozen):
    """One run of Execution: what it read, what ran it, what it made."""

    id: str
    name: str
    reads: list[str]
    ran_with: dict[str, str]
    made: list[str]
    ended_at: str
    environment: str | None = None


def sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def crate(
    *,
    title: str,
    description: str,
    created_at: str,
    files: dict[str, tuple[str, int]],
    products: list[Product],
    actions: list[Action],
) -> dict[str, Any]:
    """The ``ro-crate-metadata.json`` of the package; ``files``: each one's sha256 and size."""
    graph: list[dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": [{"@id": CRATE}, {"@id": PROCESS_RUN}],
            "about": {"@id": "./"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": title,
            "description": description,
            "datePublished": created_at,
            "conformsTo": [{"@id": PROCESS_RUN}],
            "hasPart": [{"@id": name} for name in sorted(files)],
            "mentions": [{"@id": f"#{a.id}"} for a in actions],
        },
    ]
    for name in sorted(files):
        graph.append(
            {
                "@id": name,
                "@type": "File",
                "sha256": files[name][0],
                "contentSize": str(files[name][1]),
                "encodingFormat": MEDIA.get(Path(name).suffix, "application/json"),
            }
        )
    for p in products:
        entity: dict[str, Any] = {
            "@id": f"#{p.stage}-{p.sha256[:16]}",
            "@type": "Dataset" if p.stage == "data" else "CreativeWork",
            "name": p.title,
            "additionalType": p.kind,
            "identifier": f"sha256:{p.sha256}",
            "isPartOf": {"@id": f"#stage-{p.stage}"},
        }
        if p.stale:
            entity["description"] = (
                f"Stale: it changed since it was handed on (now sha256:{p.current_sha256})."
            )
        graph.append(entity)
    for stage in STAGES:
        graph.append({"@id": f"#stage-{stage}", "@type": "CreativeWork", "name": stage})
    for a in actions:
        graph.append(
            {
                "@id": f"#{a.id}",
                "@type": "CreateAction",
                "name": a.name,
                "endTime": a.ended_at,
                "object": [{"@id": r} for r in a.reads],
                "instrument": [
                    {"@id": f"#instrument-{name}-{digest[:12]}"}
                    for name, digest in a.ran_with.items()
                ],
                "result": [{"@id": m} for m in a.made],
            }
        )
        for name, digest in a.ran_with.items():
            graph.append(
                {
                    "@id": f"#instrument-{name}-{digest[:12]}",
                    "@type": "SoftwareApplication",
                    "name": name,
                    "identifier": f"sha256:{digest}",
                }
            )
    seen: set[str] = set()
    unique = []
    for entity in graph:
        if entity["@id"] not in seen:
            seen.add(entity["@id"])
            unique.append(entity)
    return {"@context": f"{CRATE}/context", "@graph": unique}


def assemble(
    *,
    title: str,
    description: str,
    created_at: str,
    files: dict[str, bytes],
    products: list[Product],
    actions: list[Action],
    apart: dict[str, tuple[str, int]] | None = None,
) -> dict[str, bytes]:
    """Every file of the package, its RO-Crate metadata included, and a checksum list a reader
    verifies with ``sha256sum -c``. ``apart``: the sha256 and size of the files kept elsewhere,
    listed with the others and never read here."""
    body = dict(files)
    # the check a reader runs without LOGOS, shipped as source
    body["verify.py"] = Path(__file__).with_name("verify_package.py").read_bytes()
    if "splits.json" in body:  # and the one that runs it again from the data
        body["rerun.py"] = Path(__file__).with_name("rerun_package.py").read_bytes()
        # and the second computation, by other code than the harness's
        body["recount.py"] = Path(__file__).with_name("recount.py").read_bytes()
    body["products.json"] = json.dumps(
        [p.model_dump(mode="json") | {"stale": p.stale} for p in products], indent=2
    ).encode("utf-8")
    listed = {name: (sha256(data), len(data)) for name, data in body.items()} | (apart or {})
    metadata = crate(
        title=title, description=description, created_at=created_at, files=listed,
        products=products, actions=actions,
    )  # fmt: skip
    made = body["ro-crate-metadata.json"] = json.dumps(metadata, indent=2).encode("utf-8")
    listed["ro-crate-metadata.json"] = (sha256(made), len(made))
    body["SHA256SUMS"] = "".join(
        f"{digest}  {name}\n" for name, (digest, _) in sorted(listed.items())
    ).encode("utf-8")
    return body


def stopped_at(products: list[Product]) -> Stage | None:
    """The last stage that handed something on, when the project stopped before Execution: the
    package of a project that stopped early holds what it made, and says where it stopped."""
    made = {p.stage for p in products}
    if "execution" in made:
        return None
    return next((s for s in reversed(STAGES) if s in made), None)

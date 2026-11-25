"""Which steps of the writing stage must be done again when one of their products changes.

Every step's manifest names each file it read, by step and name ("contracts/SynthesisPlan.json"),
with the hash it read. A product that changes (a choice of the researcher opened again, a plan the
source showed wrong, a new result package) changes what the steps that read it would make, and
nothing else. So the steps to do again are those whose manifest read a changed file, and the steps
that read what those steps make, in the order of the pipeline. Every other step keeps its output;
a model call with the same inputs is read back from its log.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def read_by(manifest: Mapping[str, Any]) -> dict[str, str]:
    """The files a step read, with the hash it read, from its manifest."""
    return dict(manifest.get("inputs") or {})


def outputs_of(step: str, manifest: Mapping[str, Any]) -> set[str]:
    """The files a step made, as other steps name them ("<step>/<name>")."""
    return {f"{step}/{name}" for name in (manifest.get("outputs") or {})}


def affected(
    manifests: Mapping[str, Mapping[str, Any]],
    order: Sequence[str],
    changed: set[str],
) -> list[str]:
    """The steps to do again, in pipeline ``order``, when the files ``changed`` changed:
    each step that read one, then each step that read what a step to do again makes."""
    stale: list[str] = []
    dirty = set(changed)
    for step in order:
        manifest = manifests.get(step)
        if manifest is None:
            continue
        if dirty & set(read_by(manifest)):
            stale.append(step)
            dirty |= outputs_of(step, manifest)
    return stale


def changed_since(
    manifests: Mapping[str, Mapping[str, Any]], hashes: Mapping[str, str]
) -> set[str]:
    """The files whose hash now (``hashes``: "<step>/<name>" to hash) differs from the hash a
    step read."""
    return {
        name
        for manifest in manifests.values()
        for name, seen in read_by(manifest).items()
        if name in hashes and hashes[name] != seen
    }

"""The items a model judge and a human rater both label, taken from saved runs and transcripts.

Four dimensions, one judge each, every one with the label ``unknown`` besides its own two:

- ``claim_strength``: does the text say why a claim is as strong or as weak as it is;
- ``rival``: is a competing explanation of a result a real one, with support and a test;
- ``question``: is a question put to the researcher worth asking;
- ``next_idea``: is the next study a result proposes one that follows from what it leaves open.

An item is a few numbered passages (``material``), each at a ``position`` of the source: an
event's ``seq``, a path of the package, a paragraph of a report. A judge cites positions; a rater
reads the same passages. The files a rater gets hold no source name and no judge label, and their
ids are opaque (the order is shuffled with a fixed seed), so a rater is blind to both.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

UNKNOWN = "unknown"
CLIP = 1500
SEED = 20261128
PACKAGE = Path("objects") / "platform.experiment_result.v1.json"


@dataclass(frozen=True)
class Dimension:
    name: str
    labels: tuple[str, str]
    ask: str
    rubric: str


DIMENSIONS: dict[str, Dimension] = {
    d.name: d
    for d in (
        Dimension(
            "claim_strength",
            ("explained", "unexplained"),
            "Does the text say why the claim is as strong or as weak as it is?",
            "explained: the strength of the claim follows from evidence the text names (the "
            "interval, the sample, the design) and its stated limits, and the words used are no "
            "stronger than that evidence. unexplained: the strength is asserted with no reason, "
            "or a limit that changes the claim is missing, or the words outrun the evidence.",
        ),
        Dimension(
            "rival",
            ("addressed", "ritual"),
            "Is this a real competing explanation of the result, with what supports it and a "
            "test that would tell it from the claim?",
            "addressed: it names a specific alternative explanation of this result, says what in "
            "the data supports or goes against it, and names a check that would separate it from "
            "the claim. ritual: it is generic ('may be confounded'), has no support or no test, "
            "or is not an alternative to this result.",
        ),
        Dimension(
            "question",
            ("useful", "perfunctory"),
            "Is this question worth putting to the researcher?",
            "useful: it asks for something only the researcher can decide or know, is specific "
            "to this study, and a clear answer changes what happens next. perfunctory: it asks "
            "the researcher to confirm what the system already knows or could compute, is "
            "generic, vague or leading, or no answer would change anything.",
        ),
        Dimension(
            "next_idea",
            ("concrete", "generic"),
            "Does the text name a next study or analysis that follows from what this result "
            "leaves open?",
            "concrete: it names what to collect or compare, in which design, and which open "
            "limit or rival of this result it would settle. generic: it only says to replicate, "
            "to get more data or to study it further, or it does not follow from this result's "
            "limits.",
        ),
    )
}


@dataclass
class Item:
    id: str
    dimension: str
    source: str
    #: ``[{"position": "event:41", "text": "..."}]``
    material: list[dict[str, str]]

    def positions(self) -> set[str]:
        return {m["position"] for m in self.material}


def _clip(text: Any) -> str:
    return str(text if text is not None else "")[:CLIP]


def _dig(node: Any, *path: Any) -> Any:
    for step in path:
        try:
            node = node[step]
        except (KeyError, IndexError, TypeError):
            return None
    return node


def _passages(pairs: list[tuple[str, Any]]) -> list[dict[str, str]]:
    return [{"position": p, "text": _clip(t)} for p, t in pairs if t not in (None, "", [], {})]


def _package(run: Path) -> dict[str, Any] | None:
    file = run / PACKAGE
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


def _events(run: Path) -> list[dict[str, Any]]:
    file = run / "events.jsonl"
    if not file.is_file():
        return []
    return [json.loads(x) for x in file.read_text(encoding="utf-8").splitlines() if x.strip()]


def claim_items_of_run(run: Path) -> list[tuple[str, list[dict[str, str]]]]:
    erp = _package(run)
    if not erp:
        return []
    found = []
    results = erp.get("results") or {}
    verdicts = results.get("verdicts") or []
    readings = (results.get("interpretation") or {}).get("readings") or []
    for i, f in enumerate(results.get("findings") or []):
        base = f"erp:results.findings.{i}"
        pairs: list[tuple[str, Any]] = [
            (f"{base}.claim", f"claim: {f.get('claim')} ({f.get('claim_kind')})"),
            (f"{base}.identification", f.get("identification")),
        ]
        for k, limit in enumerate(f.get("limits") or []):
            pairs.append((f"{base}.limits.{k}.text", _dig(limit, "text")))
        for j, v in enumerate(verdicts):
            if v.get("hypothesis_id") == f.get("hypothesis_id"):
                pairs.append(
                    (f"erp:results.verdicts.{j}.assessment.reason", _dig(v, "assessment", "reason"))
                )
        for j, r in enumerate(readings):
            if r.get("hypothesis_id") == f.get("hypothesis_id"):
                pairs.append(
                    (f"erp:results.interpretation.readings.{j}.size.text", _dig(r, "size", "text"))
                )
        found.append((run.name, _passages(pairs)))
    return found


def claim_items_of_probe(folder: Path) -> list[tuple[str, list[dict[str, str]]]]:
    transcript = folder / "transcript.jsonl"
    if not transcript.is_file():
        return []
    finish: dict[str, Any] = {}
    for line in transcript.read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("tool") == "finish":
            finish = row.get("args") or {}
    report = str(finish.get("report") or "")
    if not report and (folder / "report.md").is_file():
        report = (folder / "report.md").read_text(encoding="utf-8")
    pairs: list[tuple[str, Any]] = [
        (f"estimate:{i}", json.dumps(e, ensure_ascii=False))
        for i, e in enumerate(finish.get("estimates") or [])
    ]
    pairs += [
        (f"report:p{k}", p) for k, p in enumerate(x for x in report.split("\n\n") if x.strip())
    ]
    material = _passages(pairs)
    return (
        [(folder.name, material)]
        if any(m["position"].startswith("report") for m in material)
        else []
    )


def rival_items_of_run(run: Path) -> list[tuple[str, list[dict[str, str]]]]:
    erp = _package(run)
    found = []
    readings = _dig(erp, "results", "interpretation", "readings") or []
    for r, reading in enumerate(readings):
        base = f"erp:results.interpretation.readings.{r}"
        for e, ex in enumerate(reading.get("explanations") or []):
            at = f"{base}.explanations.{e}"
            found.append(
                (
                    run.name,
                    _passages(
                        [
                            (f"{base}.size.text", _dig(reading, "size", "text")),
                            (f"{at}.statement", ex.get("statement")),
                            (f"{at}.support", ex.get("support")),
                            (f"{at}.against", ex.get("against")),
                            (f"{at}.test", ex.get("test")),
                        ]
                    ),
                )
            )
    return found


def idea_items_of_run(run: Path) -> list[tuple[str, list[dict[str, str]]]]:
    """The next study each reading of the evidence bundle proposes, with the limits and rivals it
    rests on and the step the finding settles."""
    file = run / "objects" / "execution.bundle.v1.json"
    bundle = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
    found = []
    findings = {f.get("hypothesis_id"): f for f in _dig(bundle, "findings") or []}
    for r, reading in enumerate(_dig(bundle, "interpretation", "readings") or []):
        base = f"bundle:interpretation.readings.{r}"
        finding = findings.get(reading.get("hypothesis_id")) or {}
        pairs: list[tuple[str, Any]] = [
            (f"{base}.would_change.next_study", _dig(reading, "would_change", "next_study")),
            (f"{base}.would_change.text", _dig(reading, "would_change", "text")),
            (f"bundle:findings.{reading.get('hypothesis_id')}.settles", finding.get("settles")),
        ]
        for k, limit in enumerate(finding.get("limits") or []):
            pairs.append((f"bundle:findings.{reading.get('hypothesis_id')}.limits.{k}", limit))
        if _dig(reading, "would_change", "next_study"):
            found.append((run.name, _passages(pairs)))
    return found


def question_items_of_run(run: Path) -> list[tuple[str, list[dict[str, str]]]]:
    found = []
    for e in _events(run):
        p = e.get("payload") or {}
        if e.get("type") != "run.gate_opened" or p.get("kind") != "question":
            continue
        options = "; ".join(str(o.get("label")) for o in p.get("options") or [])
        at = f"event:{e['seq']}"
        found.append(
            (
                run.name,
                _passages(
                    [
                        (f"{at}.header", p.get("header")),
                        (f"{at}.prompt", p.get("prompt")),
                        (f"{at}.options", options),
                    ]
                ),  # fmt: skip
            )
        )
    return found


EXTRACTORS = {
    "claim_strength": (claim_items_of_run, claim_items_of_probe),
    "rival": (rival_items_of_run,),
    "question": (question_items_of_run,),
    "next_idea": (idea_items_of_run,),
}


def collect(
    runs: list[Path], probes: list[Path], limit: int | None = None, seed: int = SEED
) -> dict[str, list[Item]]:
    """Every item of the saved runs and probe transcripts, per dimension, in a shuffled order
    with opaque ids; with ``limit`` only that many of each dimension are kept (the same seed
    keeps the same ones)."""
    rng = random.Random(seed)
    out: dict[str, list[Item]] = {}
    for name, extractors in EXTRACTORS.items():
        raw: list[tuple[str, list[dict[str, str]]]] = []
        for extract in extractors:
            sources = probes if extract is claim_items_of_probe else runs
            for folder in sources:
                raw += extract(folder)
        raw = [r for r in raw if r[1]]
        rng.shuffle(raw)
        if limit is not None:
            raw = raw[:limit]
        out[name] = [
            Item(f"{name[:2]}-{i:04d}", name, source, material)
            for i, (source, material) in enumerate(raw, 1)
        ]
    return out


def write_lines(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def export(items: dict[str, list[Item]], out: Path) -> dict[str, int]:
    """Write ``items.jsonl`` (private: the source of each item), and for the raters, per
    dimension, ``blind/<dimension>.jsonl`` (the passages and the rubric, no source, no judge) and
    ``blind/<dimension>-labels.csv`` to fill in. Returns the number of items of each dimension."""
    everything = [i for group in items.values() for i in group]
    write_lines(
        out / "items.jsonl",
        "".join(json.dumps(asdict(i), ensure_ascii=False) + "\n" for i in everything),
    )
    for name, group in items.items():
        dim = DIMENSIONS[name]
        rows = [
            {
                "id": i.id,
                "question": dim.ask,
                "rubric": dim.rubric,
                "labels": [*dim.labels, UNKNOWN],
                "material": i.material,
            }
            for i in group
        ]
        write_lines(
            out / "blind" / f"{name}.jsonl",
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        )
        write_lines(
            out / "blind" / f"{name}-labels.csv",
            "id,label,note\n" + "".join(f"{i.id},,\n" for i in group),
        )
    return {name: len(group) for name, group in items.items()}


def load_items(path: Path) -> dict[str, list[Item]]:
    out: dict[str, list[Item]] = {name: [] for name in DIMENSIONS}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = Item(**json.loads(line))
            out[item.dimension].append(item)
    return out


def read_labels(path: Path, dimension: str) -> dict[str, str]:
    """The labels of one rater, by item id; a blank label is not yet labelled and is left out. A
    label that is not one of the dimension's, or ``unknown``, is an error."""
    allowed = {*DIMENSIONS[dimension].labels, UNKNOWN}
    labels: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("label") or "").strip().lower()
            if not label:
                continue
            if label not in allowed:
                raise ValueError(
                    f"{path.name}: {row.get('id')} has label {label!r}; allowed: {sorted(allowed)}"
                )
            labels[str(row["id"]).strip()] = label
    return labels

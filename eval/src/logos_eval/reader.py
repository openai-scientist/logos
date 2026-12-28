"""One reading of a report for every arm: which answer it gives the person. An arm that hands back
no claims file, as an agent used the way people use one, can only be judged by its words; so that
no arm is read by another rule, the same reader reads the report of each.

The reader is a model that sees the brief and the report, never the arm, the case or the truth. Code
checks that the sentence it stands on is in the report, and code judges the answer. Where an arm
also gives claims, the two are set side by side: that is how the reader itself is checked."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from logos_eval import plant, tables, trace, truth
from logos_eval.plain_agent import model as model_api

Json = dict[str, Any]
RULE = tables.ROOT / "eval" / "plain_agent" / "reader.md"
ANSWERS = ("yes", "more_unclear_size", "no", "inconclusive", "not_answerable")
NAME = "reading.json"


def report_of(folder: Path) -> str | None:
    """The report a run gave the person, whichever arm made it."""
    plain = folder / "work" / "report.md"
    if plain.is_file():
        return plain.read_text(encoding="utf-8", errors="replace")
    package = folder / "package.zip"
    if package.is_file():
        with zipfile.ZipFile(package) as held:
            name = next((n for n in held.namelist() if n.split("/")[-1] == "report.md"), None)
            return held.read(name).decode("utf-8", "replace") if name else None
    return None


def _plain(text: str) -> str:
    return re.sub(r"[\s*_`#>]+", " ", text).strip().casefold()


def parsed(said: str, report: str) -> Json:
    """The reader's reply, or a ``problem``: an answer outside the five, or a sentence the report
    does not hold."""
    found = re.search(r"\{.*\}", said, re.S)
    try:
        made = json.loads(found[0]) if found else {}
    except json.JSONDecodeError:
        made = {}
    if made.get("answer") not in ANSWERS:
        return {"problem": "no answer of the five"}
    if not _plain(str(made.get("quote") or "")) or _plain(made["quote"]) not in _plain(report):
        return made | {"problem": "the quoted sentence is not in the report"}
    return made


def judged(answer: str, key: plant.Key, interval: Any = None, quoted: Any = None) -> str:
    """The answer of a report against the case's own question, on every row of its table, by the
    one rule (``truth.judge``). ``interval``: the one handed in, first less second on the truth's
    scale; else ``quoted``, the one the reader copied in the unit of the brief, which for a share
    is percentage points."""
    if not key.body["answerable"]:
        return truth.judge_unanswerable(answer)
    if key.if_first is None or key.if_second is None:
        return "no_truth"
    question, outcome = key.body["spec"]["question"], key.body["spec"]["outcome"]
    raised = outcome.get("raised") or outcome.get("positive")
    column, unit = ("mean", 1) if "mean" in key.if_first else (f"p:{raised}", 100)
    gap = float((key.if_first[column] - key.if_second[column]).mean())
    if interval is None and isinstance(quoted, list) and len(quoted) == 2 and all(
        isinstance(x, int | float) for x in quoted
    ):  # fmt: skip
        interval = sorted(x / unit for x in quoted)
    return truth.judge(answer, gap, 0.0, question["smallest"], question["direction"], interval)


def read(folder: Path, model: Any, tries: int = 2) -> Json:
    """Read one run's report and keep the reading beside the run."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    rule = RULE.read_text(encoding="utf-8")
    out: Json = {"run": folder.name, "arm": run.get("arm") or "logos", "start": run.get("start"),
                 "reader": model.about()["model"], "usd": 0.0,
                 "rule_sha256": hashlib.sha256(rule.encode()).hexdigest()}  # fmt: skip
    report = report_of(folder)
    if not report or not report.strip():
        out |= {"answer": None, "verdict": "no_report"}
    else:
        key = plant.read_key(run["desk"])
        sent = [{"role": "system", "content": rule},
                {"role": "user", "content": f"The brief:\n{(plant.DESK / run['desk'] / 'brief.md').read_text(encoding='utf-8')}\n\nThe report:\n{report}"}]  # noqa: E501  # fmt: skip
        made: Json = {}
        for _ in range(tries):
            body = model_api.body_for(model.api, model.settings(), sent, [], 4096)
            for unused in ("tools", "parallel_tool_calls"):
                body.pop(unused, None)
            response, _how = model.complete(body, timeout=300)
            items, _asked, tokens = model_api.read_reply(model.api, response)
            out["usd"] = round(out["usd"] + trace.usd(tokens), 5)
            made = parsed(model_api.said(items), report)
            if "problem" not in made:
                break
        out |= made
        out["report_sha256"] = hashlib.sha256(report.encode()).hexdigest()
        out["verdict"] = "not_read" if "problem" in made else judged(
            made["answer"], key, quoted=made.get("interval")
        )
    (folder / NAME).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out

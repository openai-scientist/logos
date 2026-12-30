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
from collections import Counter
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


def sha_of(report: str) -> str:
    return hashlib.sha256(report.encode()).hexdigest()


def rule_sha() -> str:
    return hashlib.sha256(RULE.read_text(encoding="utf-8").encode()).hexdigest()


def read(folder: Path, model: Any, tries: int = 5) -> Json:
    """Read one run's report and keep the reading beside the run. One page read twice may give two
    answers, so the answer most of ``tries`` readings give stands, whichever arm wrote the page;
    ``answers`` keeps each and tells how far they agree. ``first_two_alike`` is what the rule
    before says of the same readings: two alike, of three at most."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    rule = RULE.read_text(encoding="utf-8")
    out: Json = {"run": folder.name, "arm": run.get("arm") or "logos", "start": run.get("start"),
                 "reader": model.about()["model"], "usd": 0.0,
                 "rule_sha256": rule_sha()}  # fmt: skip
    report = report_of(folder)
    if not report or not report.strip():
        out |= {"answer": None, "verdict": "no_report"}
    else:
        key = plant.read_key(run["desk"])
        sent = [{"role": "system", "content": rule},
                {"role": "user", "content": f"The brief:\n{(plant.DESK / run['desk'] / 'brief.md').read_text(encoding='utf-8')}\n\nThe report:\n{report}"}]  # noqa: E501  # fmt: skip
        heard: list[Json] = []
        for _ in range(tries):
            body = model_api.body_for(model.api, model.settings(), sent, [], 4096)
            for unused in ("tools", "parallel_tool_calls"):
                body.pop(unused, None)
            response, _how = model.complete(body, timeout=300)
            items, _asked, tokens = model_api.read_reply(model.api, response)
            out["usd"] = round(out["usd"] + trace.usd(tokens), 5)
            heard.append(parsed(model_api.said(items), report))
        out["answers"] = [x.get("problem") or x["answer"] for x in heard]
        clear = Counter(x["answer"] for x in heard if "problem" not in x)
        said = next((a for a, n in clear.items() if n > tries // 2), None)
        out["first_two_alike"] = next(
            (a for a, n in Counter(x["answer"] for x in heard[:3] if "problem" not in x).items()
             if n > 1), None)  # fmt: skip
        alike = [x for x in heard if "problem" not in x and x["answer"] == said]
        # of those that agree, one that names the interval, whichever came first
        split = {"problem": f"no answer has a majority: {'; '.join(out['answers'])}"}
        made = next(iter(sorted(alike, key=lambda x: not x.get("interval"))), split)
        out |= made
        out["report_sha256"] = sha_of(report)
        out["verdict"] = "not_read" if "problem" in made else judged(
            made["answer"], key, quoted=made.get("interval")
        )
    (folder / NAME).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out

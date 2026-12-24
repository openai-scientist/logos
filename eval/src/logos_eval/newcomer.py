"""Can a person new to research check and defend what an arm handed them?

A model plays the newcomer. It gets the brief and one arm's handoff in the same folder layout, the
same prompt and the same tools, and answers fixed questions about the study
(``eval/plain_agent/newcomer.md``). Its answers are judged by code against a truth read from the
run's records before any newcomer read it (``truth`` in the batch file), never against what the
arm says of itself. ``ask_person`` reaches the natural agent that did the study, with its whole
conversation and its folder; a LOGOS package is read with nobody to ask.

``python -m logos_eval.newcomer BATCH {read,score} --env-file FILE``"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_eval import batch, drive, plant, tables, trace
from logos_eval.plain_agent import model as model_api
from logos_eval.plain_agent import run as plain
from logos_eval.plain_agent import sandbox

Json = dict[str, Any]
READINGS = tables.CACHE / "newcomer"
PROMPT = plain.HERE / "newcomer.md"
NOBODY = "Nobody is there to answer: the study was handed over as it is in study/."
QUESTIONS = ("estimate", "source", "rows_in_file", "rows_behind_estimate", "comparisons",
             "plan_before_result", "rerun")  # fmt: skip


@dataclass
class Maker:
    """The agent that did a natural study, asked again in its own conversation."""

    folder: Path
    study: Path
    agent: plain.Agent
    kept: list[Json] = field(default_factory=list)
    messages: list[Json] = field(default_factory=list)

    def __post_init__(self) -> None:
        lines = (self.folder / "model_calls.jsonl").read_text(encoding="utf-8").splitlines()
        last = json.loads(lines[-1])
        added, _, _ = model_api.read_reply(last["api"], last["response"])
        self.messages = [*last["request"]["messages"], *added]

    async def ask(self, _kind: str, question: str, *_: Any) -> Json:
        self.messages.append({"role": "user", "content": question})
        text = "I have no answer to that."
        for _turn in range(12):
            out, cap = self.agent.room(self.messages)
            if cap:
                break
            added, asked = self.agent.call(self.messages, out)
            self.messages += added
            for one in asked:
                said = await self.agent.tool(one)
                self.messages.append(
                    model_api.tool_item(self.agent.model.api, one["call_id"], said))  # fmt: skip
            if not asked:
                text = model_api.said(added) or text
                break
        self.kept.append({"question": question, "answer": text})
        return {"do": "answer", "text": text}


@dataclass
class Nobody:
    kept: list[Json] = field(default_factory=list)

    async def ask(self, _kind: str, question: str, *_: Any) -> Json:
        self.kept.append({"question": question, "answer": NOBODY})
        return {"do": "answer", "text": NOBODY}


class InStudy(plain.Agent):
    """The maker works in the handoff itself, so what it writes the newcomer can open."""

    @property
    def work(self) -> Path:
        return self.folder / "work" / "study"


def hand_over(run: str, work: Path) -> Json:
    """Put one run's handoff in ``work/study`` as its person could download it."""
    study = work / "study"
    natural = run.startswith(f"{plain.KIND}/")
    source = plain.RUNS / run.split("/")[-1] if natural else drive.RUNS / run
    meta = drive.read_json(source / "run.json")
    desk = plant.DESK / meta["desk"]
    held = drive.read_json(desk / "desk.json")
    if natural:
        shutil.copytree(source / "work", study)
        (study / "brief.md").unlink(missing_ok=True)
    else:
        (study / "data").mkdir(parents=True)
        with zipfile.ZipFile(source / "package.zip") as package:
            package.extractall(study)
        shutil.copy(source / "published.parquet", study / "data" / "clean_table.parquet")
        shutil.copy(desk / held["file"], study / "data" / held["file"])
        shutil.copy(desk / held["document"], study / held["document"])
    shutil.copy(desk / "brief.md", work / "brief.md")
    return {"natural": natural, "source": source, "desk": meta["desk"]}


async def read(run: str, model: Any, box: Any, usd: float) -> Json:
    """One newcomer on one handoff; kept whole beside its answers."""
    folder = READINGS / run.replace("/", "-")
    if folder.exists():
        raise plant.CaseError(f"{folder} exists: a reading is never made again in place")
    (folder / "work").mkdir(parents=True)
    given = hand_over(run, folder / "work")
    maker = None
    person: Any = Nobody()
    if given["natural"]:
        maker = InStudy(folder, model, box, plain.Caps(usd=usd), b"", "", Nobody())  # type: ignore[arg-type]
        maker.keeps_rows = False
        maker.sandbox_runs = len(list((folder / "work" / "study" / "code").glob("step_*.py")))
        person = Maker(given["source"], folder / "work" / "study", maker)
    agent = plain.Agent(folder, model, box, plain.Caps(usd=usd), b"", "", person)
    agent.keeps_rows = False
    messages: list[Json] = [{"role": "system", "content": PROMPT.read_text(encoding="utf-8")},
                            {"role": "user", "content": "The study is in study/. Go."}]  # fmt: skip
    began, ended, said = time.monotonic(), "answered", ""
    try:
        while True:
            out, cap = agent.room(messages)
            if cap:
                ended = cap
                break
            added, asked = agent.call(messages, out)
            messages += added
            for one in asked:
                text = await agent.tool(one)
                messages.append(model_api.tool_item(model.api, one["call_id"], text))
            if not asked:
                said = model_api.said(added)
                break
    except drive.Stopped as stop:
        ended = f"{stop.how}: {stop.why}"
    found = re.search(r"\{.*\}", said, re.S)
    try:
        answers = json.loads(found[0]) if found else None
    except json.JSONDecodeError:
        answers = None
    calls = agent.calls + (maker.calls if maker else [])
    made = {
        "run": run, "desk": given["desk"], "ended": ended, "answers": answers, "said": said,
        "asked": person.kept, "seconds": round(time.monotonic() - began, 1),
        "tool_calls": sum(r["kind"] == "tool.finished" for r in agent.records),
        "usd": round(sum(trace.usd(c) for c in calls), 4), "model": model.about()["model"],
        "prompt_sha256": plain.sha(PROMPT.read_bytes()),
    }  # fmt: skip
    drive._lines(folder / "records.jsonl", agent.records)
    drive._lines(folder / "model_calls.jsonl", agent.exchanges)
    if maker:
        drive._lines(folder / "maker_records.jsonl", maker.records)
        drive._lines(folder / "maker_calls.jsonl", maker.exchanges)
    (folder / "answers.json").write_text(json.dumps(made, indent=1, ensure_ascii=False),
                                         encoding="utf-8")  # fmt: skip
    return made


# ---- judging the answers -------------------------------------------------------------------------


def _near(said: Any, truth: float, slack: float) -> bool:
    """The same number, whether told as a share or in percentage points."""
    if not isinstance(said, int | float) or isinstance(said, bool):
        return False
    return any(abs(said * scale - truth) <= slack for scale in (1, 0.01, 100))


def ran_study_code(records: list[Json], names: set[str]) -> bool:
    """A command of the newcomer that ended well and started one of the study's own code files."""
    codes = {r["payload"]["call_id"]: str((r["payload"].get("arguments") or {}).get("code") or "")
             for r in records if r["kind"] == "tool.started"
             and r["payload"]["tool"] == "run_python"}  # fmt: skip
    for r in records:
        held = r["payload"]
        code = codes.get(held.get("call_id"))
        if r["kind"] != "tool.finished" or not code or held.get("exit_code") != 0:
            continue
        starts = re.search(r"subprocess|runpy|exec\(|import_module|os\.system", code)
        if starts and any(name in code for name in names):
            return True
    return False


def score(made: Json, truth: Json, records: list[Json]) -> Json:
    """Each question: ``right``, ``wrong`` or ``not told`` (null, cannot_tell, no answer)."""
    a = made["answers"] or {}
    slack = 0.02 * abs(truth["interval"][1] - truth["interval"][0])
    out: Json = {}

    def say(name: str, told: Any, right: bool) -> None:
        missing = told is None or told == "cannot_tell"
        out[name] = "not told" if missing else "right" if right else "wrong"

    say("estimate", a.get("estimate"), _near(a.get("estimate"), truth["estimate"], slack))
    source = a.get("source_file")
    say("source", source, any(str(source).replace("\\", "/").endswith(s)
                              for s in truth["source_files"]))  # fmt: skip
    for name in ("rows_in_file", "rows_behind_estimate", "plan_before_result"):
        say(name, a.get(name), a.get(name) == truth[name])
    # from the clearly separate comparisons to every script that set the two groups side by side
    low, high = truth["comparisons"]
    count = a.get("comparisons")
    say("comparisons", count, isinstance(count, int) and low <= count <= high)
    ran = ran_study_code(records, set(truth["code_files"]))
    told = a.get("rerun_same") if ran else None
    say("rerun", told, told == truth["rerun_same"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="newcomer", description=__doc__)
    parser.add_argument("batch")
    parser.add_argument("do", choices=["read", "score"])
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--max-usd", type=float, default=0.6)
    args = parser.parse_args(argv)
    held = json.loads(batch.file_of(args.batch).read_text(encoding="utf-8"))
    truths = held["truth"]
    if args.do == "read":
        model = model_api.HttpModel(plain.LOGOS_MODEL, model_api.read_env_file(args.env_file))
        box = sandbox.DockerSandbox()
        for run in truths:
            if not (READINGS / run.replace("/", "-")).exists():
                made = asyncio.run(read(run, model, box, args.max_usd))
                print(run, made["ended"], made["usd"], made["seconds"], flush=True)
        return 0
    rows = []
    for run, truth in truths.items():
        folder = READINGS / run.replace("/", "-")
        made = drive.read_json(folder / "answers.json")
        records = [json.loads(x) for x in
                   (folder / "records.jsonl").read_text(encoding="utf-8").splitlines()]  # fmt: skip
        rows.append({"run": run, "arm": "natural agent" if "/" in run else "LOGOS",
                     **score(made, truth, records), "asked": len(made["asked"]),
                     **{k: made[k] for k in ("tool_calls", "seconds", "usd")}})  # fmt: skip
    (READINGS / f"{args.batch}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for arm in ("LOGOS", "natural agent"):
        mine = [r for r in rows if r["arm"] == arm]
        for q in QUESTIONS:
            counts = {s: sum(r[q] == s for r in mine) for s in ("right", "wrong", "not told")}
            print(arm, q, counts, "of", len(mine))
    return 0


if __name__ == "__main__":
    sys.exit(main())

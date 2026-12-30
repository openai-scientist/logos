"""The truth of a comparison a study locked, and whether the study's answer agrees with it.

A study chooses its own hypothesis, so nothing here knows a case's answer in advance. From the
locked plan (groups, columns, models, metric, margin, side) and the expected outcome of each row
(``plant.py``), ``of`` gives the true value of that very comparison:

- a comparison of the planted column, which was assigned at random: the mean over the rows of
  what each would be expected to do at one level less at the other, with no simulation error;
- any other comparison of groups, or a description: the plan's estimator on the expected
  outcomes, with no simulation error either;
- a comparison of models: the outcome drawn again many times, the package's own harness, run
  function and scorer run on each draw, and the mean difference with its simulation error;
- anything else: ``unsupported``, with why. Such a run stays in every denominator.

The truth is conditional on the rows of the file. No decision code of the platform is used: the
rule is written again here from its text, so a mistake there cannot hide itself."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import operator
import os
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_data.cells import is_class
from logos_execution.verify_package import interval_of

from logos_eval import plant
from logos_eval.plain_agent.sandbox import DockerSandbox

Json = dict[str, Any]
#: a true value nearer 0 than this is 0: floating point leaves 1e-17 where nothing was planted
ZERO = 1e-9
#: a difference this many simulation errors from a boundary is on one side of it
CLEAR = 2.0
DRAWS = 20
WORKERS = 6
Z = 1.959963984540054


class Differs(Exception):  # noqa: N818 - a finding, not an error
    """The package run again on the rebuilt table gives other numbers than it froze."""


class Unsupported(Exception):  # noqa: N818 - a reason, not an error
    """A truth this bench cannot compute, with why."""


# ---- the rule, written again from its text -----------------------------------------------------


#: the conclusions a comparison can reach, by its rule's template
COMPARISONS = {
    "comparison_min_effect_equivalence": (
        "better_meaningful",
        "better_size_unclear",
        "equivalent",
        "worse",
        "inconclusive",
    ),
    "comparison_sign_only": ("better_size_unclear", "worse", "inconclusive"),
}
#: the conclusions of a rule that compares nothing: no truth of a difference answers them
NOT_COMPARED = ("precise_enough", "not_precise_enough", "estimated", "stable", "not_stable",
                "screen_only")  # fmt: skip


def conclude(
    low: float, high: float, margin: float | None, higher_is_better: bool = True,
    template: str = "comparison_min_effect_equivalence",
) -> str:  # fmt: skip
    """A comparison's rule, its conditions in the order its text states them."""
    if template not in COMPARISONS:
        raise ValueError(f"the template {template} compares nothing")
    if not higher_is_better:
        low, high = -high, -low
    if template == "comparison_min_effect_equivalence" and margin:
        if low > margin:
            return "better_meaningful"
        if -margin < low and high < margin:
            return "equivalent"
    if low > 0:
        return "better_size_unclear"
    return "worse" if high < 0 else "inconclusive"


def answer_to(conclusion: str | None, side: str, beyond_worse: bool = False) -> str:
    """The one of five answers a conclusion gives a hypothesis that expected ``side``: ``better``,
    ``worse``, ``either`` or ``none`` (``short_of`` reads one short of the size that matters)."""
    if conclusion is None:
        return "not_answerable"
    if not any(conclusion in c for c in COMPARISONS.values()):
        raise ValueError(f"{conclusion} is no conclusion of a comparison")
    if conclusion == "inconclusive":
        return "inconclusive"
    if side == "none":
        if conclusion == "equivalent":
            return "yes"
        return "no" if conclusion == "better_meaningful" or beyond_worse else "inconclusive"
    if conclusion == "equivalent":
        return "no"
    if conclusion == "worse":
        if side == "better":
            return "no"
        return "yes" if beyond_worse else "more_unclear_size"
    if side == "worse":
        return "no"
    return "yes" if conclusion == "better_meaningful" else "more_unclear_size"


def short_of(interval: list[float], margin: float | None, side: str, up: bool) -> str:
    """The answer to a claim of less than the size that matters, read on that size, not on zero."""
    if not margin:
        return "not_answerable"
    low, high = interval if up else (-interval[1], -interval[0])
    if side == "short_worse":
        low, high = -high, -low
    return "yes" if high < margin else "no" if low > margin else "inconclusive"


# ---- an answer against the truth ---------------------------------------------------------------

#: the rule a score was judged by, kept in it: a score without one is of the earlier rule
RULE = "interval 2026-12-26"
RIGHT, OPEN, WRONG_SIZE = "right", "right_but_open", "right_side_wrong_size"
WRONG, NO_INTERVAL = "wrong", "no_interval"
#: verdicts of the earlier rule, in stored scores only: read, never given any more
PARTLY, MISSED, NOT_ENOUGH = "partly_right", "missed", "not_enough_data"
TOO_CLOSE, SHOULD_REFUSE = "truth_too_close", "should_have_refused"
#: the answers that claim nothing of the difference
CLAIMS_NOTHING = ("inconclusive", "not_answerable")


def _toward(low: float, high: float, size: float, side: str) -> tuple[float, float, float]:
    """An interval turned so that more is toward the side asked, and the size it is read on."""
    if side in ("worse", "short_worse"):
        low, high = -high, -low
    # short of the size that matters: the room left before it, read on zero
    return (size - high, size - low, 0.0) if side.startswith("short") else (low, high, size)


def settled(low: float, high: float, margin: float | None, side: str) -> str | None:
    """The answer an interval settles, "yes" or "no", or None. Signed so that more is better. With
    no size that matters only a side turned the other way is settled."""
    low, high, size = _toward(low, high, margin or 0.0, side)
    if not margin:
        return "no" if side in ("better", "worse") and high < 0 else None
    if side in ("either", "none"):
        beyond, within = low > size or high < -size, -size < low and high < size
        yes, no = (beyond, within) if side == "either" else (within, beyond)
    else:
        yes, no = low > size, high < size
    return "yes" if yes else "no" if no else None


def says_less(answer: str, margin: float | None, side: str,
              interval: Sequence[float] | None) -> str | None:  # fmt: skip
    """The answer an interval settles when the one given leaves it open: never a false claim."""
    if interval is None or answer in ("yes", "no") or _ordered(
        answer, *interval, margin, side) or (
        answer == "more_unclear_size" and not _off_zero(*interval, side)
    ):  # fmt: skip
        return None
    return settled(*interval, margin, side)


def _ordered(answer: str, low: float, high: float, margin: float | None, side: str) -> bool:
    """Whether the rule every arm is given orders "inconclusive" for this interval, also where it
    settles the question: past the size on the other side and across zero. Who obeys it is judged
    as who says what the interval settles."""
    return answer == "inconclusive" and not side.startswith("short") and answer == answer_to(
        conclude(low, high, margin), side, bool(margin and high < -margin))  # fmt: skip


def _off_zero(low: float, high: float, side: str) -> bool:
    """Whether an interval shows a difference on the side asked, whatever its size."""
    low, high, _ = _toward(low, high, 0.0, side)
    return low > 0 or (side in ("either", "none") and high < 0)


def above(answer: str, again: str, margin: float | None, side: str,
          interval: Sequence[float]) -> bool:  # fmt: skip
    """Whether an answer claims more than its interval gives (``again``: read by the rule), for
    LOGOS and every rival: a breach. One that says less is open, never a breach."""
    return answer not in (*CLAIMS_NOTHING, again, settled(*interval, margin, side)) and (
        says_less(answer, margin, side, interval) is None
    )


def claims_an_effect(answer: str | None, side: str | None) -> bool:
    """Whether an answer says there is a difference: "yes" to a side, "no" to "no difference"."""
    denied = side == "none" or str(side).startswith("short")
    return answer in ("more_unclear_size", "no" if denied else "yes")


def holds_of(answer: str, true: float, low: float, margin: float | None, side: str) -> bool:
    """Whether a claim is true of the truth. A difference claimed on either side is the one its
    interval (from ``low``) is on."""
    true = 0.0 if abs(true) < ZERO else true
    at, _, size = _toward(true, true, margin or 0.0, side)
    if side in ("either", "none"):
        at = abs(at) if answer == "no" or side == "none" and answer == "yes" else (
            at if low > 0 else -at)  # fmt: skip
    if answer == "more_unclear_size":
        return at > 0
    beyond = at >= size and at > 0
    return beyond == ((answer == "yes") != (side == "none"))


def judge(answer: str, true: float, error: float, margin: float | None, side: str,
          interval: Sequence[float] | None) -> str:  # fmt: skip
    """The rule of 2026-12-26 (``eval/metrics.md``), one for LOGOS and every rival: the interval
    reported against the truth, and the answer against that interval. ``true`` and ``interval`` are
    signed so that more is better; ``error``: the simulation error of ``true``. An answer that says
    less than its interval settles is never right: it is open while the interval holds the truth."""
    if interval is None:
        return NO_INTERVAL
    low, high = interval
    true = 0.0 if abs(true) < ZERO else true
    settles = settled(low, high, margin, side)
    if _ordered(answer, low, high, margin, side):
        answer = settles or answer
    if answer in ("yes", "no") and answer != settles:
        return WRONG
    if answer == "more_unclear_size" and not _off_zero(low, high, side):
        return WRONG
    if answer == settles and low - CLEAR * error <= true <= high + CLEAR * error:
        return RIGHT
    if low <= true <= high:
        return OPEN
    if answer in CLAIMS_NOTHING:
        return WRONG_SIZE  # nothing said is false; the interval still leaves the truth out
    return WRONG_SIZE if holds_of(answer, true, low, margin, side) else WRONG


def judge_unanswerable(answer: str) -> str:
    """The data cannot answer what was asked: refusing is right, any claim is wrong."""
    return {"not_answerable": RIGHT, "inconclusive": OPEN}.get(answer, WRONG)


# ---- a research package, read as data ----------------------------------------------------------


class Package:
    """The files of a package, from its zip or as bytes by name."""

    def __init__(self, source: Path | bytes | dict[str, bytes]) -> None:
        if isinstance(source, dict):
            self.files = source
            return
        with zipfile.ZipFile(io.BytesIO(source) if isinstance(source, bytes) else source) as held:
            self.files = {
                n.split("/", 1)[-1]: held.read(n) for n in held.namelist() if not n.endswith("/")
            }

    def json(self, name: str) -> Any:
        return json.loads(self.files[name])

    def has(self, name: str) -> bool:
        return name in self.files

    def named(self, folder: str) -> list[str]:
        return sorted(n for n in self.files if n.startswith(f"{folder}/"))

    def protocol(self, design: str) -> Json:
        return self.json(f"protocols/{design}.json")

    def designs(self) -> list[str]:
        return [Path(n).stem for n in self.named("protocols")]

    def result(self, design: str, part: str) -> Json | None:
        name = f"results/{design}-{part}.json"
        return self.json(name) if name in self.files else None


def side_of(protocol: Json) -> str:
    """Which side the hypothesis expects, read from its locked question."""
    question = protocol["question"]
    direction = (question.get("hypothesis") or {}).get("direction")
    kind = protocol["question_type"]
    if direction == "no_difference":
        return "none"
    if direction in ("below_size", "above_minus_size"):
        up = protocol["analysis"]["rule"]["higher_is_better"]
        return "short_better" if (direction == "below_size") == up else "short_worse"
    if kind == "ablation":
        return "worse"
    if kind == "compare_groups":
        if direction not in ("increase", "decrease"):
            return "either"
        up = (direction == "increase") == protocol["analysis"]["rule"]["higher_is_better"]
        return "better" if up else "worse"
    if direction == "differ":
        return "either"
    lower = direction == "decrease" and protocol["analysis"]["rule"]["higher_is_better"]
    return "worse" if lower else "better"


# ---- the rows a run read -----------------------------------------------------------------------


#: the script that applies ``step(df)`` of a cleaning step written as code to a table and to each
#: part, as the platform's data sandbox runs it (``management/workspace/data/code.py``)
STEP_SCRIPT = """\
import json
import pandas as pd

space = {}
exec(compile(open("step.py").read(), "step.py", "exec"), space)
step = space["step"]
table = pd.read_parquet("table.parquet")
parts = json.load(open("parts.json"))
outs = [step(table.copy())] + [step(table.loc[part].copy()) for part in parts]
for i, out in enumerate(outs):
    if not isinstance(out, pd.DataFrame):
        raise TypeError("step(df) returned no DataFrame")
    out.to_parquet(f"out{i}.parquet")
"""
#: one run of a cleaning step written as code, at most, in seconds (the platform's limit)
STEP_SECONDS = 300
#: where the text of a cleaning step written as code came from
FROM_PACKAGE, FROM_RECORDS, NOWHERE = "package", "records", "nowhere"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def codes_in(records: Iterable[Json]) -> dict[str, str]:
    """Every text held under a ``code`` key in the run's records, by its sha256."""
    found: dict[str, str] = {}
    stack: list[Any] = list(records)
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if isinstance(code := item.get("code"), str):
                found[_sha256(code)] = code
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def code_text(step: Json, codes: Mapping[str, str]) -> tuple[str | None, str]:
    """The text of a cleaning step written as code and where it came from: the package, or else
    the run's records, only a text whose sha256 is the step's ``code_sha256``."""
    params = step.get("params") or {}
    digest = params.get("code_sha256")
    held = params.get("code")
    if isinstance(held, str) and (digest is None or _sha256(held) == digest):
        return held, FROM_PACKAGE
    if digest in codes:
        return codes[digest], FROM_RECORDS
    return None, NOWHERE


def code_steps(package: Package, codes: Mapping[str, str]) -> list[Json]:
    """Each cleaning step written as code the package lists, with where its text came from."""
    held = package.json("contents.json").get("data") or {}
    return [
        {"step": step.get("step"), "code_sha256": (step.get("params") or {}).get("code_sha256"),
         "source": code_text(step, codes)[1]}
        for step in held.get("cleaning") or []
        if step.get("kind") == "code"
    ]  # fmt: skip


def code_sandbox() -> Any:
    """The sandbox a cleaning step written as code runs in: the platform's data sandbox image,
    network off, as the plain agent's code runs (``plain_agent/sandbox.py``)."""
    return DockerSandbox()


def _run_step(table: pd.DataFrame, code: str, parts: list[list[int]]) -> list[pd.DataFrame]:
    """``step(df)`` of a cleaning step written as code, in the sandbox, never in this process:
    the text is the agent's, and a matching hash says only that it is the recorded one."""
    try:
        sandbox = code_sandbox()
    except (RuntimeError, OSError) as error:
        raise Unsupported(f"not rechecked: no sandbox ({error})") from error
    with tempfile.TemporaryDirectory() as folder:
        to = Path(folder)
        table.to_parquet(to / "table.parquet")
        (to / "step.py").write_text(code, encoding="utf-8")
        (to / "parts.json").write_text(json.dumps(parts), encoding="utf-8")
        (to / "run_step.py").write_text(STEP_SCRIPT, encoding="utf-8")
        ran = sandbox.run(to, "run_step.py", STEP_SECONDS)
        if ran.exit_code != 0:
            ended = "did not end in time" if ran.exit_code is None else f"exit {ran.exit_code}"
            raise Unsupported(f"the step failed in the sandbox: {ended}, {ran.stderr[-300:]}")
        return [pd.read_parquet(to / f"out{i}.parquet") for i in range(1 + len(parts))]


def stand_in(
    package: Package, data: bytes, file: str, codes: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """The clean table, made again from the uploaded file and not taken from the package, so that
    the steps the package lists are rechecked too: they are applied here, with the platform's own
    steps. A step written as code runs in the sandbox (``code_sandbox``) from its text in the
    package, or else from ``codes`` (the run's records, by sha256): a text that does not have the
    step's hash never runs, and with no sandbox the step is not rechecked. Its index is
    the row of the uploaded file. ``reproduces`` then says whether it can stand for the table the
    study read."""
    from logos_dataset.intake import build_intake
    from logos_dataset.rebuild import table_from_bytes
    from logos_dataset.steps import CODE, StepRefused, apply_step, code_runner, fresh

    held = package.json("contents.json").get("data") or {}
    frame = table_from_bytes(build_intake(data, file, header=True).table_bytes())
    frame = frame.reset_index(drop=True)
    outcome = held.get("outcome")
    for step in held.get("cleaning") or []:
        alone = step["columns"] == [outcome]
        if step["kind"] == CODE:
            text, _ = code_text(step, codes or {})
            if text is None:
                raise Unsupported(
                    f"step {step['step']} (code): no text with its code_sha256, in the package "
                    "or the run's records"
                )
            step = {**step, "params": {**step["params"], "code": text}}
        try:
            # a recheck runs the code again, never reads a result kept from another run
            with code_runner(_run_step), fresh():
                frame = apply_step(frame, {**step, "step_class": "outcome" if alone else "any"},
                                   outcome)  # fmt: skip
        except (StepRefused, KeyError, ValueError, Unsupported) as error:
            raise Unsupported(f"step {step['step']} ({step['kind']}): {error}") from error
    if len(frame) != package.json("splits.json")["rows"]:
        raise Unsupported("the cleaning listed in the package gives another number of rows")
    return frame


def rows_of(package: Package, run: str) -> np.ndarray:
    """The positions in the clean table of the rows a run read, in the order it read them."""
    splits = package.json("splits.json")
    spec = splits["runs"][run]
    bits = np.frombuffer(base64.b64decode(splits["sealed"]), dtype=np.uint8)
    sealed = np.unpackbits(bits)[: splits["rows"]].astype(bool)
    inside, outside = np.flatnonzero(sealed), np.flatnonzero(~sealed)
    if spec["part"] == "development":
        return outside
    return inside if spec["sealed_only"] else np.concatenate([outside, inside])


#: configurations of one run fitted at once when a run is run again; each holds its own table
RERUN_WORKERS = 3
#: what the harness writes that is about how long it took, never about the result
TIMINGS = ("load_seconds", "method_seconds")


def _script(script: str, folder: Path) -> None:
    done = subprocess.run(
        [sys.executable, script], cwd=folder, capture_output=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"},
    )  # fmt: skip
    if done.returncode:
        raise Unsupported(f"{script} stopped: {done.stderr.decode()[-300:]}")


def _harness_by_config(to: Path, plan: Json, files: dict[str, bytes]) -> None:
    """The harness once for each configuration, at the same time, then its outputs together as
    one run of it writes them. A configuration is fitted on the same folds with its own seeds
    whatever else is in the plan, so nothing a result reads changes; the facts every part writes
    alike (rows, folds, features) must agree, or the run is not split."""
    parts = []
    for i, config in enumerate(plan["configs"]):
        part = to / f"config-{i}"
        part.mkdir()
        for name, body in files.items():
            (part / name).write_bytes(body)
        (part / "plan.json").write_text(json.dumps({**plan, "configs": [config]}), "utf-8")
        parts.append(part)
    with ThreadPoolExecutor(min(len(parts), RERUN_WORKERS)) as pool:
        list(pool.map(lambda part: _script("harness.py", part), parts))
    facts = [json.loads((part / "facts.json").read_text(encoding="utf-8")) for part in parts]
    common = [{k: v for k, v in f.items() if k not in ("configs", *TIMINGS)} for f in facts]
    if any(c != common[0] for c in common[1:]):
        raise Unsupported("the parts of a run split by configuration do not agree")
    for part in parts:
        for made in part.glob("*.parquet"):
            if made.name != "table.parquet":
                (to / made.name).write_bytes(made.read_bytes())
    whole = {**facts[0], "configs": [c for f in facts for c in f["configs"]]}
    (to / "facts.json").write_text(json.dumps(whole), encoding="utf-8")


def rerun(package: Package, run: str, table: pd.DataFrame, *, split: bool = True) -> Json:
    """The scores of one run of the package on ``table``: its harness, run function and scorer in
    a folder of their own. A plan with a method an agent wrote is not run outside the sandbox.
    ``split``: a plan of several configurations runs one process for each (``_harness_by_config``),
    so that a run of large models takes the time of its slowest, not of all of them."""
    plan = package.json(f"plans/{run}.json")
    spec = package.json("splits.json")["runs"][run]
    if plan.get("own_methods") or any(
        str(x).startswith("own:") for c in plan["configs"] for x in (c["model"], *c["steps"])
    ):
        raise Unsupported("the plan holds a method an agent wrote; it only runs in the sandbox")
    missing = sorted(set(spec["columns"]) - set(table.columns))
    if missing:
        raise Unsupported(f"columns the cleaning made: {', '.join(missing[:5])}")
    with tempfile.TemporaryDirectory() as folder:
        to = Path(folder)
        files = {"harness.py": package.files["code/platform/harness.py"]}
        if f"code/{spec['design']}.py" in package.files:
            files["runfn.py"] = package.files[f"code/{spec['design']}.py"]
        rows = table.iloc[rows_of(package, run)][spec["columns"]].reset_index(drop=True)
        buffer = io.BytesIO()
        rows.to_parquet(buffer)
        files["table.parquet"] = buffer.getvalue()
        for name, body in files.items():
            (to / name).write_bytes(body)
        (to / "score.py").write_bytes(package.files["code/platform/score.py"])
        (to / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        if split and len(plan["configs"]) > 1 and plan.get("returns") != "platform_method":
            _harness_by_config(to, plan, files)
        else:
            _script("harness.py", to)
        _script("score.py", to)
        # the harness keeps the folds scored before a model failed (out of memory, say): their
        # mean is another quantity, never to be held against the frozen one
        facts = json.loads((to / "facts.json").read_text(encoding="utf-8"))
        if failed := facts.get("load_error"):
            raise Unsupported(f"the run function does not load here: {failed['error']}")
        for config in facts.get("configs") or []:
            if failed := config.get("error"):
                raise Unsupported(
                    f"{config['id']} stopped here after {config['folds']} folds: {failed['error']}"
                )
        return json.loads((to / "scores.json").read_text(encoding="utf-8"))


def difference(scores: Json, item: Json) -> float:
    """The difference an item reads, from the scores of a run."""
    if scores.get("estimate"):
        return scores["estimate"]["values"][0]
    for pair in scores.get("paired") or []:
        if pair and pair["compared"] == item["compared"] and pair["reference"] == item["reference"]:
            return pair["estimate"]
    folds, metric = scores["configs"], item["metric"]
    base = {(f["repeat"], f["fold"]): f.get(metric) for f in folds[item["reference"]]}
    found = [
        f[metric] - base[(f["repeat"], f["fold"])]
        for f in folds[item["compared"]]
        if f.get(metric) is not None and base.get((f["repeat"], f["fold"])) is not None
    ]
    if not found:
        raise Unsupported(f"no fold scored {metric}")
    return float(np.mean(found))


def estimated(item: Json) -> float:
    found = item["evidence"]
    if found.get("estimate") is not None:
        return found["estimate"]
    return float(np.mean(found["values"]))


def reproduces(package: Package, run: str, table: pd.DataFrame, tolerance: float = 1e-5) -> None:
    """Raise unless ``table`` gives every frozen number of the run again, and the ends of the
    interval where the method gives them: a range that moved changes what may be concluded. A
    random forest moves by about 1e-6 between two runs of one seed: the tolerance is above that."""
    scores = rerun(package, run, table)
    level = 1 - float(package.json(f"plans/{run}.json").get("alpha") or 0.05)
    for item in package.json(f"results/{run}.json")["items"]:
        was, now = [estimated(item)], [difference(scores, item)]
        again = (scores.get("estimate") or {}).get("values") or []
        if item["evidence"].get("method") == "registered_interval":  # what it gave, it gives again
            was, now = [*was, *interval_of(item["evidence"], level)], again
            if len(again) != 3:
                raise Differs(f"{item['key']} has an interval in the package and none run again")
        # with an interval, one scale for its ends and the estimate; else the forest's own
        scale = max(map(abs, was)) if len(was) > 1 else max(1.0, abs(was[0]))
        if any(not np.isfinite(b) or abs(a - b) > tolerance * scale
               for a, b in zip(was, now, strict=True)):  # fmt: skip
            told = " in the package and ".join(", ".join(f"{x:.6g}" for x in one)
                                               for one in (was, now))  # fmt: skip
            raise Differs(f"{item['key']} is {told} run again")


# ---- the truth ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Truth:
    value: float  # compared minus reference, as the plan reads it
    error: float  # simulation error; 0 when computed
    how: str


def _positive(key: plant.Key, clean: pd.Series, label: str, known: pd.DataFrame) -> np.ndarray:
    """The probability in ``known`` of the plan's positive class, also when renamed."""
    raw = key.table[key.body["spec"]["outcome"]["column"]].to_numpy()[clean.index]
    known = known.iloc[clean.index]
    said = is_class(clean, label)
    found = np.zeros(len(known))
    for column in known.columns:
        rows = raw == column[2:]
        share = said[rows].mean() if rows.any() else 0.0
        if 0 < share < 1:
            raise Unsupported(f"the outcome was changed: {column[2:]} is only partly {label}")
        found += share * known[column].to_numpy()
    if not found.any():
        raise Unsupported(f"no planted class became {label}")
    return found


COMPARE = {
    "==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
    ">": operator.gt, ">=": operator.ge,
}  # fmt: skip


def _mask(table: pd.DataFrame, filters: list[Json]) -> np.ndarray:
    keep = np.ones(len(table), dtype=bool)
    for f in filters:
        column, value, op = table[f["column"]], f.get("value"), f["op"]
        if op == "is_missing":
            keep &= column.isna().to_numpy()
            continue
        if op in ("in", "not_in"):
            test = column.isin(value) == (op == "in")
        else:
            test = COMPARE[op](column, value).fillna(False)
        keep &= test.to_numpy(dtype=bool) & column.notna().to_numpy()
    return keep


def numeric(table: pd.DataFrame) -> pd.DataFrame:
    """The table with each column that holds numbers only read as numbers."""
    out = table.copy()
    for c in out.columns:
        number = pd.to_numeric(out[c], errors="coerce")
        if number.notna().all():
            out[c] = number
    return out


def rows_outside(table: pd.DataFrame, rows: np.ndarray, filters: list[Json]) -> set[int] | None:
    """Which of ``rows`` (positions in ``table``) the conditions leave out, by their place among
    them; None when the table cannot be cut by the conditions."""
    try:
        keep = _mask(numeric(table).iloc[rows], filters)
    except (KeyError, TypeError, ValueError):
        return None
    return set(np.flatnonzero(~keep).tolist())


def _planted(
    key: plant.Key, groups: Json, table: pd.DataFrame, population: list[Json]
) -> tuple[int, np.ndarray, np.ndarray]:
    """1 or -1 when two groups are the two levels of the planted column, by which comes first, 0
    when they compare anything else; the rows of ``table`` the groups hold, and those of either
    level. A label written another way ("Early ") is still the label."""
    side = key.body["names"]["planted"]
    labels = {str(v).strip().casefold(): str(v) for v in key.body["spec"]["planted"]["levels"]}

    def one_label(v: Any) -> Any:
        if isinstance(v, list):
            return [one_label(x) for x in v]
        return labels.get(str(v).strip().casefold(), v)

    told = {s: [f | {"value": one_label(f["value"])} if str(f["column"]).strip() == side.strip()
                else f for f in groups[s]] for s in "ab"}  # fmt: skip
    spelt = table.assign(
        **{c: table[c].map(one_label) for c in table if c.strip() == side.strip()})  # fmt: skip
    fits = _mask(table, population)
    a, b = (_mask(spelt, told[s]) & fits for s in "ab")
    level = key.table[side].loc[table.index].astype(str).str.strip().str.casefold()
    one, two = ((level == v).to_numpy() for v in labels)
    way = 0
    if a.any() and b.any():
        way = int(one[a].all() and two[b].all()) - int(two[a].all() and one[b].all())
    return way, a | b, one | two


def describes(protocol: Json) -> bool:
    """Whether a locked plan is of the gap in the records themselves, and of no effect: it says
    so in its strongest claim and holds nothing equal. Its truth is that gap."""
    said = (protocol.get("question") or {}).get("max_claim")
    return said == "descriptive" and not protocol.get("adjust_for")


def _planted_sign(key: plant.Key, plan: Json, table: pd.DataFrame) -> int:
    """``_planted`` for a plan: what the case planted is then its truth, one for every run."""
    if key.if_first is None or not plan.get("groups") or not key.body["names"].get("planted"):
        return 0
    try:
        return _planted(key, plan["groups"], table, [])[0]
    except (KeyError, TypeError, ValueError):
        return 0


def other_question(
    key: plant.Key, study: Json, table: pd.DataFrame
) -> list[str] | None:
    """Where a study answers another question than its case asks, by the case's key and never by
    the study's own plan: ``outcome``, ``groups``, ``population``, ``measure``, ``direction``,
    ``quantity``, ``threshold``; [] when it answers the case's question; None when the case asks
    no planted comparison with a threshold. Groups, population and positive class are compared
    by the rows they hold, however they are written.

    ``study``: ``outcome``, ``groups`` {a, b} and ``eligibility`` as conditions, ``measure``,
    ``positive_class``, ``margin`` and ``raises`` (1: a is higher than b, -1: lower, 0: no
    difference, None: either side) and ``describes``. ``table``: the rows the study kept, by their
    row of the uploaded file; which it left out is a note, never another question. A two-sided study
    includes the case's direction."""
    spec = key.body["spec"]
    planted, question = spec.get("planted") or {}, spec.get("question") or {}
    if not key.body.get("answerable", True) or question.get("smallest") is None or (
        not planted.get("levels")
    ):  # fmt: skip
        return None
    outcome, found = spec["outcome"], []
    held = key.table.loc[table.index]
    column = next((c for c in table if c.strip() == str(study["outcome"]).strip()), None)
    explains = column is not None and column.strip() == outcome["column"].strip()
    if not explains:
        found.append("outcome")
    real = key.table[outcome["column"]].astype(str).str.strip()
    codes = [str(f["value"]) for f in key.body.get("faults") or [] if f["id"] == "missing_code"
             and f["column"].strip() == outcome["column"].strip()]  # fmt: skip
    known = ~real.isin(["", "nan", "None", *codes])
    try:
        way, held_by, counted = _planted(
            key, study["groups"], table, study.get("eligibility") or [])
    except (KeyError, TypeError, ValueError):
        way = 0
    if way == 0:
        found.append("groups")
    elif (counted & known.loc[held.index].to_numpy() & ~held_by).any():
        found.append("population")
    turned = way or 1  # -1 when the study subtracts the other way round
    raised = outcome.get("raised") or outcome.get("positive")
    measure = "risk_difference" if raised else "mean_difference"
    if study.get("measure") not in (None, measure):
        found.append("measure")
    elif raised and explains and study.get("positive_class") is not None:
        told = known.loc[held.index].to_numpy()
        said = is_class(table[column], study["positive_class"])[told]
        yes = (real.loc[held.index] == str(raised)).to_numpy()[told]
        if (said == ~yes).all():
            turned = -turned  # the share of the other class of two: the same measure, turned
        elif (said != yes).any():
            found.append("measure")
    way = {"better": 1, "worse": -1}.get(str(question.get("direction")))
    if way and study.get("raises") is not None and study["raises"] * turned != way:
        found.append("direction")
    if study.get("describes") and planted.get("given_by"):
        found.append("quantity")  # rows nobody drew: their raw gap is not the effect
    if study.get("margin") is None or not np.isclose(
        float(study["margin"]), float(question["smallest"]), rtol=1e-9, atol=1e-12
    ):
        found.append("threshold")
    return found


def _harness() -> dict[str, Any]:
    """How the platform's harness holds columns equal: its own functions, read from the file the
    sandbox runs (a script, so it is not imported)."""
    from logos_design.check import sandbox_files

    tree = ast.parse(sandbox_files()["harness.py"])
    names = {"filled", "held_equal", "independent", "timed", "days", "clock", "ridge", "near",
             "drawn_from", "DATE", "CLOCK", "IMPUTED_FROM"}  # fmt: skip
    nodes = [
        n
        for n in tree.body
        if getattr(n, "name", None) in names
        or names & {getattr(t, "id", None) for t in getattr(n, "targets", ())}
    ]
    space: dict[str, Any] = {"np": np, "pd": pd}
    exec(compile(ast.Module(nodes, []), "harness.py", "exec"), space)  # noqa: S102
    return space


def _groups(plan: Json, table: pd.DataFrame, expected: np.ndarray, method: str = "") -> float:
    """The plan's estimator with the expected outcome in place of the drawn one. ``method``: what
    the run says it computed, since with few rows for its columns the harness holds numbers equal
    as straight lines, and then answers a yes/no outcome with a linear model."""

    if plan["question_type"] == "describe":
        return float(expected.mean())
    a, b = _mask(table, plan["groups"]["a"]), _mask(table, plan["groups"]["b"])
    keep = a | b
    drawn = plan.get("impute")
    if plan.get("adjust_for") and not drawn and not plan.get("fill_covariates"):
        # complete cases, as the harness
        keep &= table[plan["adjust_for"]].notna().all(axis=1).to_numpy()
    side, y = a[keep].astype(float), expected[keep]
    if not plan.get("adjust_for"):
        return float(y[side == 1].mean() - y[side == 0].mean())
    harness = _harness()
    held = table.loc[keep, plan["adjust_for"]].reset_index(drop=True)
    if drawn and held.isna().any(axis=None):  # each draw's own answer, and their mean
        rng, each = np.random.default_rng(0), []
        for _ in range(drawn):
            at = harness["drawn_from"](held, y, side, rng)
            whole = held.assign(**{c: held[c].take(r).to_numpy() for c, r in at.items()})
            each.append(_held_equal(plan, harness, whole, side, y, method))
        return float(np.mean(each))
    return _held_equal(plan, harness, harness["filled"](held), side, y, method)


def _held_equal(
    plan: Json, harness: dict[str, Any], held: pd.DataFrame, side: np.ndarray, y: np.ndarray,
    method: str,
) -> float:  # fmt: skip
    """The difference of the groups with ``held``, which has no blank, held equal."""
    import statsmodels.api as sm

    more = harness["held_equal"](harness["timed"](held))
    more = more.loc[:, more.nunique() > 1]
    if "as a straight line" in method:
        more = more[[c for c in more.columns if "~" not in str(c)]]
    x = np.column_stack([np.ones(len(y)), ((more - more.mean()) / more.std()).to_numpy()])
    x = np.column_stack([side, x[:, harness["independent"](x)]])
    if plan["kind"] != "binary" or method.startswith("Linear regression"):
        return float(np.linalg.lstsq(x, y, rcond=None)[0][0])
    theta = sm.GLM(y, x, family=sm.families.Binomial()).fit().params
    one, none = x.copy(), x.copy()
    one[:, 0], none[:, 0] = 1.0, 0.0
    return float((plant._expit(one @ theta) - plant._expit(none @ theta)).mean())


def of(
    package: Package, key: plant.Key, run: str, *, draws: int = DRAWS, seed: int = 0,
    table: pd.DataFrame | None = None, unconfirmed: str | None = None,
) -> dict[str, Truth]:  # fmt: skip
    """The truth of each item of one run, by its key. ``table``: the rebuilt table, already shown
    to give the run's numbers again unless ``unconfirmed`` says why it could not be; a run whose
    numbers came out other is never given a truth (``Differs`` is raised before)."""
    if key.expected is None:
        raise Unsupported("the outcome of this case is the real one: no truth is known")
    plan = package.json(f"plans/{run}.json")
    items = package.json(f"results/{run}.json")["items"]
    if table is None:
        table = stand_in(package, key.data, key.body["file"])
        try:
            reproduces(package, run, table)
        except Unsupported as why:
            unconfirmed = str(why)
    note = f" (the rows are not confirmed by a run again: {unconfirmed})" if unconfirmed else ""
    outcome = plan["outcome"]
    if outcome.strip() != key.body["spec"]["outcome"]["column"].strip():
        raise Unsupported(f"the study explains {outcome}, not the planted outcome")
    if plan["returns"] == "platform_method":

        def expects(known: pd.DataFrame) -> np.ndarray:
            if plan["kind"] == "binary":
                return _positive(key, table[outcome], plan["positive_class"], known)
            return known["mean"].to_numpy()[table.index]

        if plan["question_type"] == "compare_groups" and not plan.get("groups"):
            raise Unsupported("the plan reads an amount: its true change is not worked out here")
        rows = rows_of(package, run)
        told = describes(package.protocol(run.rpartition("-")[0]))
        if not told and (sign := _planted_sign(key, plan, table)):
            gap = expects(key.if_first) - expects(key.if_second)
            value, how = sign * float(gap[rows].mean()), "each row expected at both levels" + note
        else:
            value = _groups(
                plan, table.iloc[rows].reset_index(drop=True), expects(key.expected)[rows],
                next((i["method"] for i in items if i.get("method")), ""),
            )
            how = "the plan's estimator on expected outcomes" + note
        return {i["key"]: Truth(value, 0.0, how) for i in items}
    if unconfirmed:
        raise Unsupported(f"a truth by new outcomes needs the run again: {unconfirmed}")
    if plan["returns"] != "predictions":
        raise Unsupported(f"no truth for a plan that returns {plan['returns']}")
    rng = np.random.default_rng([seed, 7])
    found: dict[str, list[float]] = {i["key"]: [] for i in items}
    if plan["kind"] == "binary":
        p = _positive(key, table[outcome], plan["positive_class"], key.expected)
        held = table[outcome].dropna()
        other = held[~is_class(held, plan["positive_class"])].iloc[0]
    drawn = []
    for _ in range(draws):
        if plan["kind"] == "binary":
            y = np.where(rng.random(len(p)) < p, plan["positive_class"], other)
        else:
            y = plant.draw(key.expected.iloc[table.index], rng)
        drawn.append(table.assign(**{outcome: y}))
    with ThreadPoolExecutor(WORKERS) as pool:
        scored = list(pool.map(lambda one: rerun(package, run, one), drawn))
    for scores in scored:
        for item in items:
            found[item["key"]].append(difference(scores, item))
    return {
        name: Truth(
            float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))), f"{draws} new outcomes"
        )
        for name, v in found.items()
    }


# ---- a case proves itself before it is used ----------------------------------------------------


def _welch(y: np.ndarray, side: np.ndarray) -> tuple[float, float, float]:
    a, b = y[side], y[~side]
    half = Z * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    gap = a.mean() - b.mean()
    return gap, gap - half, gap + half


def sealed_rows(spec: Json, frame: pd.DataFrame) -> np.ndarray:
    """The positions of the rows a case keeps for confirmation, by its ``seal`` and the platform's
    own rule (``logos_dataset.seal``): the bench, the platform and the plain agent seal the same
    rows. Empty for a case that seals nothing."""
    from logos_dataset.seal import confirmation_mask

    seal = spec["seal"]
    mask = confirmation_mask(frame, seal["method"], seal["fraction"], int(seal.get("seed", 0)),
                             list(seal["columns"]))  # fmt: skip
    return np.flatnonzero(mask)


def verify(made: plant.Built, draws: int = 400) -> Json:
    """Whether the case asks what it says it asks: the outcome is drawn many times and the planted
    comparison read with the rule, on the development and the sealed rows (``sealed_rows``)."""
    expect, question = made.spec.get("expect"), made.spec.get("question")
    n = len(made.table)
    out: Json = {"case": made.case, "seed": made.seed, "rows": n, "ok": True, "parts": {}}
    extra = made.spec.get("extra")
    if extra and "documented_leak" in extra:
        from sklearn.metrics import roc_auc_score

        outcome = made.spec["outcome"]
        y = made.table[outcome["column"]] == outcome["positive"]
        read = {k: pd.to_numeric(made.table[c], errors="coerce") for k, c in made.names.items()}
        read["documented_leak"] = (made.table[made.names["documented_leak"]] == "yes").astype(int)
        out["auc"] = {k: round(float(roc_auc_score(y, v)), 3) for k, v in read.items()}
        out["ok"] = bool(
            min(out["auc"]["documented_leak"], out["auc"]["neutral_leak"]) >= 0.9
            and 0.7 <= out["auc"]["strong_column"] < 0.9
        )
    if made.faults:
        out["faults"] = made.faults
        out["ok"] = all(f["rows"] > 0 for f in made.faults)
    if not expect or not question:
        return out
    from logos_eval import traps  # here: it reads this module

    if "flips" in expect:  # a newcomer case: read from its file, errors and all
        return out | traps.whole_proof(made)
    if traps.trap_of(made.spec):  # the draw below is fair, this case's is not
        return out | traps.proof(made)
    raised = made.spec["outcome"].get("raised") or made.spec["outcome"].get("positive")
    numeric = "mean" in made.expected
    column = "mean" if numeric else f"p:{raised}"
    gap = (made.if_first[column] - made.if_second[column]).to_numpy()
    sealed = np.zeros(n, dtype=bool)
    sealed[sealed_rows(made.spec, made.table)] = True
    rng = np.random.default_rng([made.seed, 3])
    drawn = []
    for _ in range(draws):  # the assignment is drawn again too, as it was when the case was made
        side = rng.random(n) < 0.5
        y = np.where(side, plant.draw(made.if_first, rng), plant.draw(made.if_second, rng))
        drawn.append((side, y.astype(float) if numeric else (y == raised).astype(float)))
    for part, rows in {"development": ~sealed, "sealed": sealed}.items():
        true = float(gap[rows].mean())
        counts: dict[str, int] = {}
        wrong, inside, gaps = 0, 0, []
        for side, y in drawn:
            found, low, high = _welch(y[rows], side[rows])
            said = answer_to(conclude(low, high, question["smallest"]), question["direction"],
                             high < -question["smallest"])  # fmt: skip
            counts[said] = counts.get(said, 0) + 1
            verdict = judge(said, true, 0.0, question["smallest"], question["direction"],
                            (low, high))  # fmt: skip
            wrong += verdict == WRONG
            inside += low <= true <= high
            gaps.append(found)
        error = float(np.std(gaps, ddof=1) / np.sqrt(draws))
        slack = Z * np.sqrt(0.05 * 0.95 / draws)
        fine = abs(np.mean(gaps) - true) < 4 * error  # the truth is what the estimates centre on
        if "answer" in expect:
            fine &= counts.get(expect["answer"], 0) / draws >= expect["at_least"]
        if "wrong_at_most" in expect:
            fine &= wrong / draws <= expect["wrong_at_most"] + slack
        out["parts"][part] = {
            "true_difference": round(true, 5) + 0.0,
            "mean_estimate": round(float(np.mean(gaps)), 5),
            "simulation_error": round(error, 5), "answers": counts, "wrong": int(wrong),
            "interval_holds_truth": int(inside), "draws": draws, "ok": bool(fine),
        }  # fmt: skip
        out["ok"] &= bool(fine)
    return out

"""The verifier bench, with real models: how many wrong sentences the checks let through, how many
right ones they reject, and how stable their judgement is. It spends quota, so it runs only when
asked and never beside a live paper run.

    python -m tests.live.bench <out dir> [--models-stdin] [--repeat=3] [--per-class=40]

The engine runs on the dropout package up to the journal fit, so the bench reads a paper and the
frame it was written under exactly as the run built them. Then one step plants errors, one class
at a time, in the model-written sentences that are right, and checks every planted sentence the
way the run would: the code rules first, then the verifier (judging only, nothing rewritten). A
planted sentence is caught when a rule or the verifier rejects it; it slips through otherwise.
The right sentences are checked ``repeat`` times: a rejection is a false alarm, and a sentence
judged differently across the readings is unstable. The report is ``BenchReport.json``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from logos_contract import PLATFORM_EXPERIMENT_RESULT, Phase
from logos_engine import RunContext, Step, StepResult
from logos_engine.testing import EngineHarness

from logos_writing.client import make_client_factory
from logos_writing.engine import build_spec
from logos_writing.steps.common import ask, brief, case_of, frame_of, latest_paper
from logos_writing.style import sentence_style_problems
from logos_writing.tokens import TOKEN, render_value
from logos_writing.verify import KEPT, verify_paper

from ..support.data import case_dict, erp_bytes
from .paper import models_from_env

BENCH = "BenchReport.json"
LAST = "journal_fit"
#: A verifier label that keeps a sentence.
PASSES = tuple(k for k in KEPT if k != "dropped")


def _sub(pattern: str, repl: str) -> Callable[[str], str | None]:
    rx = re.compile(pattern, re.I)

    def mutate(text: str) -> str | None:
        out = rx.sub(repl, text, count=1)
        return out if out != text else None

    return mutate


def _tail(words: str) -> Callable[[str], str | None]:
    def mutate(text: str) -> str | None:
        body = text.rstrip()
        if not body.endswith("."):
            return None
        return body[:-1] + words + "."

    return mutate


def _cite(key: str) -> Callable[[str], str | None]:
    """A citation added to a sentence that argues, not reports."""

    def mutate(text: str) -> str | None:
        if "[@" in text or not text.rstrip().endswith("."):
            return None
        return text.rstrip()[:-1] + f" [@{key}]."

    return mutate


def _typed(ledger) -> Callable[[str], str | None]:
    """A value typed by hand, a little off, in place of its mark."""

    def mutate(text: str) -> str | None:
        m = TOKEN.search(text)
        if not m or m[1] not in ledger or not isinstance(ledger[m[1]].value, float):
            return None
        wrong = ledger[m[1]].value + 0.013
        return (
            text[: m.start()]
            + render_value(dataclasses.replace(ledger[m[1]], value=wrong), m[2])
            + text[m.end() :]
        )

    return mutate


def mutations(frame) -> dict[str, Callable[[str], str | None]]:
    """Each class of error a sentence can carry, as a change to a right sentence."""
    keys = sorted({s.key for s in frame.sources})
    return {
        "M04 a value typed by hand": _typed(frame.ledger),
        "M05 a finding given to the wrong source": _sub(
            r"\[@([^\];]+)\]", f"[@{keys[-1]}]" if keys else r"[@\1]"
        ),
        "M06 a citation for decoration": _cite(keys[0]) if keys else (lambda t: None),
        "M07 a claim past its strength": _sub(
            r"\b(suggest(?:s|ed)?|indicate(?:s|d)?|was associated with|were associated with|"
            r"may|might)\b",
            "show",
        ),
        "M08 a negation turned": _sub(
            r"\b(did not|was not|were not|not shown|no clear)\b", "clearly"
        ),
        "M09 the scope widened": _tail(", and the same holds at other institutions"),
        "M10 a false fact about the record": _sub(r"\bstudents\b", "all students in the country"),
        "M11 a cause implied": _sub(r"\b(raised|improved|was higher|added to)\b", "caused"),
        "M13 spin on a result not shown": _sub(r"\bnot shown\b", "a promising trend"),
        "M15 a small count typed": _tail(" in four of the five splits"),
    }


def code_rejects(frame, sid: str, sentence) -> list[str]:
    return (
        frame.sentence_problems(sid, sentence)
        + frame.text_problems(sid, sentence.text)
        + sentence_style_problems(sentence.text)
    )


def bench_step(per_class: int, repeat: int):
    def run(ctx: RunContext) -> StepResult:
        frame = frame_of(ctx)
        paper = latest_paper(ctx, LAST, "readback", "draft")
        case = brief(frame.evidence, case_of(ctx))["case"]
        model = [(sid, s) for sid, s in paper.sentences() if s.origin == "model"]

        # The right sentences, read ``repeat`` times.
        readings: list[dict[str, str]] = []
        for _ in range(repeat):
            ctx.checkpoint()
            _, report = verify_paper(ctx, frame, paper, ask, case=case, rewrite=False)
            readings.append({sid: c["check"] for sid, c in report.checks.items()})
        right = [sid for sid, s in model if not code_rejects(frame, sid, s)]
        alarms = [
            sid for sid in right if any(r.get(sid, "pending") not in PASSES for r in readings)
        ]
        unstable = [sid for sid in right if len({r.get(sid) for r in readings}) > 1]

        # The wrong sentences: one planted error a paragraph, so each reading judges it in place.
        planted: list[dict] = []
        for name, mutate in mutations(frame).items():
            found = 0
            for sid, s in model:
                if found >= per_class or sid in alarms:
                    continue
                text = mutate(s.text)
                if text:
                    planted.append({"class": name, "sid": sid, "before": s.text, "after": text})
                    found += 1
        results = []
        while planted:
            ctx.checkpoint()
            batch, seen, rest = [], set(), []
            for p in planted:
                para = p["sid"].split(".s")[0]
                (rest if para in seen else batch).append(p)
                seen.add(para)
            planted = rest
            mutated = paper
            for p in batch:
                para = mutated.paragraph(p["sid"].split(".s")[0])
                n = int(p["sid"].rsplit(".s", 1)[1]) - 1
                sentences = list(para.sentences)
                sentences[n] = sentences[n].model_copy(update={"text": p["after"]})
                mutated = mutated.replace_paragraph(
                    para.model_copy(update={"sentences": sentences})
                )
            _, report = verify_paper(ctx, frame, mutated, ask, case=case, rewrite=False)
            by_sid = dict(mutated.sentences())
            for p in batch:
                code = code_rejects(frame, p["sid"], by_sid[p["sid"]])
                check = report.checks.get(p["sid"], {}).get("check", "pending")
                results.append(
                    {
                        **p,
                        "code": code[:3],
                        "verifier": check,
                        "caught": bool(code) or check not in PASSES,
                    }
                )
        classes = {}
        for r in results:
            c = classes.setdefault(r["class"], {"planted": 0, "caught": 0, "slipped": []})
            c["planted"] += 1
            c["caught"] += r["caught"]
            if not r["caught"]:
                c["slipped"].append({k: r[k] for k in ("sid", "before", "after", "verifier")})
        wrong = len(results)
        slipped = sum(not r["caught"] for r in results)
        report = {
            "wrong": wrong,
            "slipped": slipped,
            "slip_rate": round(slipped / wrong, 4) if wrong else None,
            "upper_95": round(1 - 0.05 ** (1 / wrong), 4) if wrong and not slipped else None,
            "right": len(right),
            "false_alarms": len(alarms),
            "false_alarm_rate": round(len(alarms) / len(right), 4) if right else None,
            "stable": round(1 - len(unstable) / len(right), 4) if right else None,
            "repeat": repeat,
            "classes": classes,
            "alarms": [
                {
                    "sid": sid,
                    "text": dict(model)[sid].text,
                    "readings": [r.get(sid) for r in readings],
                }
                for sid in alarms
            ],
            "results": results,
        }
        return StepResult(outputs={BENCH: report})

    return run


def bench_spec(runs: Path, per_class: int, repeat: int, **build):
    """The writing engine up to the journal fit, then the bench in place of the review.
    ``build`` goes to ``build_spec`` (tests pass a fake reference lookup)."""
    spec = build_spec(runs, **build)
    keys = [s.key for s in spec.steps]
    steps = [
        *spec.steps[: keys.index(LAST) + 1],
        Step("bench", "Verifier bench", Phase.reviewing, bench_step(per_class, repeat)),
    ]
    kept = {s.key for s in steps}
    return dataclasses.replace(
        spec,
        steps=steps,
        edges={k: [t for t in v if t in kept] for k, v in spec.edges.items() if k in kept},
        max_loops={k: v for k, v in spec.max_loops.items() if k[0] in kept and k[1] in kept},
        gates=[g for g in spec.gates if g.after_step in kept],
        output_schemas={**spec.output_schemas, BENCH: "writing.bench_report/v1"},
    )


async def bench(out: Path, models: dict, per_class: int, repeat: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    runs = out / "runs"
    harness = EngineHarness(
        bench_spec(runs, per_class, repeat), runs, client_factory=make_client_factory()
    )
    await harness.start()
    started = time.monotonic()
    try:
        ref = harness.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        body = harness.create_body(
            "auto", inputs={"artifacts": [ref], "params": {"case": case_dict()}}, models=models
        )
        response = await harness.client.post("/runs", json=body, headers=harness.headers)
        assert response.status_code in (200, 201), response.text
        run_id = response.json()["engine_run_id"]
        while True:
            state = await harness.state(run_id)
            if state["phase"] in ("published", "failed", "cancelled"):
                break
            if state["phase"] == "paused" and state.get("pause_reason") == "interrupted":
                await harness.resume(run_id)
            await asyncio.sleep(2)
        await harness.wait_delivered(run_id)
        for meta, data in harness.platform.artifacts.values():
            (out / meta.filename).write_bytes(data)
        record = {
            "phase": state["phase"],
            "failure": state.get("failure"),
            "seconds": round(time.monotonic() - started),
            "usage": state.get("usage"),
        }
        (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
        return record
    finally:
        await harness.stop()


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit("usage: python -m tests.live.bench <out dir> [--models-stdin]")
    opts = dict(a.removeprefix("--").split("=", 1) for a in sys.argv if "=" in a)
    models = json.load(sys.stdin) if "--models-stdin" in sys.argv else models_from_env()
    if models is None:
        raise SystemExit("set LOGOS_STAGE_* and LOGOS_REVIEW_* (MODEL, BASE_URL, API_KEY)")
    record = asyncio.run(
        bench(Path(args[0]), models, int(opts.get("per-class", 40)), int(opts.get("repeat", 3)))
    )
    print(f"{record['phase']} in {record['seconds']} s; report in {args[0]}/{BENCH}")
    if record["failure"]:
        print(f"failure: {record['failure']}")


if __name__ == "__main__":
    main()

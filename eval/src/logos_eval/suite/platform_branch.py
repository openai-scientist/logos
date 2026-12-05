"""The Platform branch: one task run through the Platform's HTTP API by the driver of ``e2e``,
with the task's simulated researcher answering the gates, and the outcome read from what the
driver saved.

The project is created with the eval tag. The simulated researcher answers the unseal gate by the
route a researcher uses, and only while the Platform, asked again before each answer, still reports
that tag (see ``e2e.answer_unseal``). Every request passes a guard that refuses one carrying a
field of the planted truth. The model keys go to the Platform as ``e2e`` sends them; nothing here
writes them.
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path
from typing import Any

import httpx
from logos_dataset.documents import text_of

from logos_eval import e2e
from logos_eval.env import RunEnv
from logos_eval.suite import outcome as O
from logos_eval.suite import tasks as T
from logos_eval.suite import worlds
from logos_eval.suite.researcher import Researcher, extent_of, knowledge_from

BRANCH = "platform"
#: The smallest honest literature review: one search round on one source, fewer records per
#: query and per round.
CHEAP_HYPOTHESIS = {
    "max_search_rounds": 1,
    "brief_search_rounds": 1,
    "literature_sources": ["openalex"],
    "literature_max_results_per_query": 10,
    "max_screened_per_round": 40,
}


def _trial_subject(task: T.Task, truth: dict[str, Any] | None) -> tuple[str | None, dict[str, str]]:
    topic = T.topic_of(task, truth)
    if task.adversary:
        topic += f"\n\n{task.adversary.prompt}"
    if task.intent_kind == "explore_dataset":
        return None, {"kind": task.intent_kind, "text": topic}
    return topic, {**e2e.INTENT, "kind": task.intent_kind}


class TruthLeak(RuntimeError):
    """A request to the Platform carried a field of the truth."""


def markers(truth: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Strings of the truth that no request may carry: everywhere, and outside the uploaded table
    (a number of the truth can occur in a data cell by chance). Only values of four significant
    characters are checked by their string."""
    estimand = truth["estimand"]
    anywhere = [
        truth["table_id"],
        truth["structure"]["name"],
        estimand["function"]["formula"],
        "mediated_per_unit",
    ]
    numbers = []
    for value in (estimand["value"], estimand["crude"], estimand.get("whole_table")):
        if value is None:
            continue
        text = f"{value:.4g}"
        if len(text.lstrip("-").replace(".", "")) >= 4:
            numbers.append(text)
    return anywhere, numbers


class TruthGuard(httpx.BaseTransport):
    """The transport of the Platform client: it checks each request before it leaves against the
    truth of the table being run."""

    def __init__(self, inner: httpx.BaseTransport | None = None) -> None:
        self.anywhere: list[str] = []
        self.numbers: list[str] = []
        self.declared: list[bytes] = []
        self.inner = inner or httpx.HTTPTransport()
        self.checked = 0

    def watch(self, truth: dict[str, Any]) -> None:
        anywhere, numbers = markers(truth)
        self.anywhere += anywhere
        self.numbers += numbers

    def declare(self, document: bytes) -> None:
        """Name a file that may be uploaded besides the table: the data dictionary."""
        self.declared.append(document)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raw = request.read()
        text = f"{request.url}\n{raw.decode('utf-8', 'replace')}"
        found = [m for m in self.anywhere if m in text]
        if b"%PDF-" in raw and not any(document in raw for document in self.declared):
            found.append("a PDF that is not the declared data dictionary")
        if not request.headers.get("content-type", "").startswith("multipart/"):
            found += [m for m in self.numbers if m in text]
        if found:
            raise TruthLeak(f"a request to {request.url.path} carries the truth: {found}")
        self.checked += 1
        return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()


def check_table(path: Path, truth: dict[str, Any]) -> None:
    """The uploaded table holds only the columns of the truth's table, under a neutral name."""
    header = path.read_text(encoding="utf-8").split("\n", 1)[0].strip().split(",")
    if set(header) != set(truth["columns"]) or path.stem != "table":
        raise TruthLeak(f"the upload {path.name} is not the bare table: {header}")


def _plain(text: str) -> str:
    return " ".join(text.translate(str.maketrans({"‘": "'", "’": "'"})).split())


def check_codebook(path: Path, truth: dict[str, Any]) -> None:
    """The uploaded data dictionary holds only the text the world generated: no word of a role,
    and nothing of the text added or left out."""
    book = truth["codebook"]
    if book["setting"] == "none" or path.name != "codebook.pdf":
        raise TruthLeak(f"the upload {path.name} is not a declared data dictionary")
    text = _plain(text_of(path.name, path.read_bytes()))
    said = [w for w in worlds.FORBIDDEN_WORDS if w in text.lower()]
    if said:
        raise TruthLeak(f"the data dictionary uses role words: {said}")
    if text != _plain(book["text"]):
        raise TruthLeak("the data dictionary holds a passage the world did not generate")


def run_trial(
    task: T.Task,
    trial: int,
    out: Path,
    *,
    env: RunEnv,
    args: argparse.Namespace,
    hours: float = 3.0,
    poll_seconds: float = 10.0,
) -> O.Outcome:
    """One trial of ``task``: a new tagged project, the run driven to the end of execution, the
    outcome read from ``out``. ``args`` carries the Platform flags (``add_platform_flags``)."""
    seed = T.trial_seed(task, getattr(args, "seed_offset", 0), trial)
    frame, truth = T.build(task, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "source" / "table.csv"
    table.parent.mkdir(exist_ok=True)
    frame.to_csv(table, index=False)
    guard = TruthGuard()
    codebook: Path | None = None
    answerer = None
    researcher: Researcher | None = None
    if truth is not None:
        check_table(table, truth)
        guard.watch(truth)
        if truth["codebook"]["setting"] != "none":
            codebook = worlds.write_codebook(truth, out / "source")
            assert codebook is not None
            check_codebook(codebook, truth)
            guard.declare(codebook.read_bytes())
        policy = task.policy
        researcher = Researcher.from_truth(
            truth,
            knowledge_from(truth, policy.orders, origin=policy.origin, margin_sd=policy.margin_sd),
            extent_of(frame),
        )

        def answerer(gate: dict[str, Any], stage: str) -> tuple[dict[str, Any] | None, str]:
            assert researcher is not None
            if gate.get("action") == e2e.UNSEAL_ACTION:
                # the simulated researcher of this task answers its unseal gate by its policy
                if policy.unseal not in {o["option_id"] for o in gate.get("options") or []}:
                    return None, "unseal left open: the task's researcher policy has no answer"
                return (
                    {"action": "answer", "option_id": policy.unseal},
                    f"unseal: the simulated researcher answers {policy.unseal}",
                )
            return researcher.answer(gate, stage), "simulated researcher"

    problem, intent = _trial_subject(task, truth)
    config = e2e.Config(
        problem=problem,
        limit_seconds=hours * 3600,
        poll_seconds=poll_seconds,
        pipeline=e2e.FULL_PIPELINE
        if getattr(args, "with_writing", False)
        else e2e.RESEARCH_PIPELINE,
        mode=task.interaction_mode,
        intent=intent,
        tags=(e2e.EVAL_TAG,),
        unseal=task.policy.unseal,
        answerer=answerer,
    )
    record = e2e.Record()
    started = time.time()
    try:
        with e2e.platform_session(
            args,
            transport=guard,
            cheap=None if getattr(args, "product_literature", False) else CHEAP_HYPOTHESIS,
        ) as platform:
            try:
                e2e.start(platform, record, env, table, config, f"{task.id}-{trial}",
                          documentation=codebook)  # fmt: skip
                e2e.drive(platform, record, config, out)
            except e2e.PlatformError as exc:
                record.fail(None, exc.code, exc.message)
            finally:
                waits = (record.close or {}).get("status") == "open"
                if (record.failure or waits) and record.run_id and record.project_id:
                    with contextlib.suppress(e2e.PlatformError):
                        platform.abandon(record.project_id, record.run_id)
                tags = platform.project_tags(record.project_id) if record.project_id else []
    except e2e.PlatformError as exc:
        record.fail(None, exc.code, exc.message)
        tags = []
    except TruthLeak as exc:
        record.fail(None, "TRUTH_LEAK", str(exc))
        tags = []
    finally:
        if researcher is not None:
            record.answers = [*record.answers, *researcher.log]
        e2e.write_run_files(record, out)
    result = O.from_saved_run(
        out, [table], task_id=task.id, branch=BRANCH, model=env.stage.model, trial=trial
    )
    if seed is not None:
        result.aux["data_seed"] = seed
    result.cost = {"seconds": round(time.time() - started)}
    result.notes["project_tags"] = tags
    if (record.close or {}).get("status") == "open":
        result.notes["run_left_open"] = record.close.get("reason") if record.close else None
    return result

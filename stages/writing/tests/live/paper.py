"""A real run of the engine on the dropout package: real models, real reference lookups and a real
PDF compile. It needs the models in the environment and tectonic on the PATH, so it is opt-in.

    python -m tests.live.paper <out dir> [--models-stdin] [--until=<step>] [--resume]
        [--cards=<evidence json>] [--outline]
    (from stages/writing)

Models come from LOGOS_STAGE_* and LOGOS_REVIEW_* (MODEL, BASE_URL, API_KEY, optional PROVIDER),
or with ``--models-stdin`` as the ``models`` object of a run request read from standard input, the
way the Platform hands them to an engine. With ``--until=<step>`` the run is cancelled once that
step is done, so a change to the early stages is checked without writing the paper. A run that
pauses on its token budget is resumed with more, as a researcher raises it on the Platform, at most
``RAISES`` times; each raise is in ``run.json``. With ``--resume`` the paused run already in the
output directory goes on instead of a new one starting. With ``--cards=<file>`` the literature
cards a hypothesis-stage run published go in beside the package, as the Platform passes them.
With ``--outline`` the run ends after the contracts and publishes the manuscript tree, as the
Platform's outline pipeline sets it (``stop_after``).
Keys stay in memory: nothing here prints, logs or writes them. Every artifact the run publishes
is written to the output directory, with ``run.json`` (phase, failure, time, usage, events).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE
from logos_engine.testing import EngineHarness

from logos_writing.client import make_client_factory
from logos_writing.engine import build_spec

from ..support.data import case_dict, erp_bytes

ROLES = ("STAGE", "REVIEW")
#: The tokens a researcher adds when a run pauses on its budget, and how many times.
RAISE = 4_000_000
RAISES = 3
#: The run's budget for a live run: the stage's own cap, so every check, the review and its
#: revision run and the run is judged on the whole paper.
STAGE_TOKENS = 20_000_000


def models_from_env() -> dict | None:
    models = {}
    for role in ROLES:
        prefix = f"LOGOS_{role}_"
        if not all(os.environ.get(prefix + s) for s in ("MODEL", "BASE_URL", "API_KEY")):
            return None
        models[role.lower()] = {
            "provider": os.environ.get(prefix + "PROVIDER") or "openai_compatible",
            "model": os.environ[prefix + "MODEL"],
            "base_url": os.environ[prefix + "BASE_URL"],
            "api_key": os.environ[prefix + "API_KEY"],
        }
    return models


async def write_paper(
    out: Path,
    models: dict,
    settings: dict | None = None,
    until: str | None = None,
    resume: bool = False,
    cards: bytes | None = None,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    runs = out / "runs"
    # The engine takes up a run it finds in its runs folder, and a new request for the same stage
    # run returns that run: a fresh run needs an empty folder.
    if not resume and runs.exists() and any(d.is_dir() for d in runs.iterdir()):
        raise SystemExit(f"{runs} already holds a run: use --resume, or an empty folder")
    harness = EngineHarness(
        build_spec(runs), runs, client_factory=make_client_factory(), settings=settings
    )
    await harness.start()
    started = time.monotonic()
    try:
        raises: list[dict] = []
        if resume:
            (run_dir,) = [d for d in runs.iterdir() if d.is_dir()]
            run_id = run_dir.name
        else:
            refs = [harness.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")]
            if cards is not None:
                refs.append(harness.platform.add_input(HYPOTHESIS_EVIDENCE, cards, "evidence-1"))
            body = harness.create_body(
                "auto",
                inputs={"artifacts": refs, "params": {"case": case_dict()}},
                models=models,
                token_budget=STAGE_TOKENS,
            )
            response = await harness.client.post("/runs", json=body, headers=harness.headers)
            assert response.status_code in (200, 201), response.text
            run_id = response.json()["engine_run_id"]
        while True:
            state = await harness.state(run_id)
            if state["phase"] in ("published", "failed", "cancelled"):
                break
            paused = state["phase"] == "paused" and state.get("pause_reason")
            # The Platform resumes a run the model service interrupted; here the harness does.
            if paused == "interrupted":
                await harness.resume(run_id, {"models": models})
            elif paused == "budget":
                if len(raises) == RAISES:
                    break
                raises.append({"at": state.get("step_key"), "tokens": RAISE})
                await harness.resume(run_id, {"models": models, "token_budget": RAISE})
            keys = [step.key for step in harness.spec.steps]
            if until in keys and state.get("step_key") in keys[keys.index(until) + 1 :]:
                await harness.cancel(run_id)
                state = await harness.wait_phase(run_id, "cancelled", timeout=120)
                break
            await asyncio.sleep(2)
        await harness.wait_delivered(run_id)
        for meta, data in harness.platform.artifacts.values():
            (out / meta.filename).write_bytes(data)
        record = {
            "phase": state["phase"],
            "failure": state.get("failure"),
            "seconds": round(time.monotonic() - started),
            "usage": state.get("usage"),
            "budget_raises": raises,
            "events": [
                {"type": e.type, "summary": (e.payload or {}).get("summary")}
                for e in harness.platform.events
            ],
        }
        (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
        return record
    finally:
        await harness.stop()


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit(
            "usage: python -m tests.live.paper <out dir> [--models-stdin] [--until=<step>]"
            " [--resume] [--cards=<evidence json>] [--outline]"
        )
    models = json.load(sys.stdin) if "--models-stdin" in sys.argv else models_from_env()
    if models is None:
        raise SystemExit("set LOGOS_STAGE_* and LOGOS_REVIEW_* (MODEL, BASE_URL, API_KEY)")
    until = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--until=")), None)
    cards = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cards=")), None)
    record = asyncio.run(
        write_paper(
            Path(args[0]),
            models,
            until=until,
            resume="--resume" in sys.argv,
            settings={"stop_after": "contracts"} if "--outline" in sys.argv else None,
            cards=Path(cards).read_bytes() if cards else None,
        )
    )
    print(f"{record['phase']} in {record['seconds']} s; artifacts in {args[0]}")
    if record["failure"]:
        print(f"failure: {record['failure']}")


if __name__ == "__main__":
    main()

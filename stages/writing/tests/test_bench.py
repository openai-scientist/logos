"""The verifier bench's own machinery, on the model double: it plants each class of error, and
counts what the checks catch and what they reject wrongly."""

import json

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_engine.testing import EngineHarness

from .live.bench import BENCH, bench_spec
from .support.author import AuthorFactory
from .support.data import FakeSources, case_dict, erp_bytes
from .test_engine import _published


async def test_the_bench_plants_errors_and_reports_what_slipped(tmp_path):
    spec = bench_spec(
        tmp_path / "runs", per_class=3, repeat=2, fetch_factory=lambda ctx: FakeSources()
    )
    h = EngineHarness(spec, tmp_path / "runs", client_factory=AuthorFactory())
    await h.start()
    try:
        ref = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        run = await h.create("auto", inputs={"artifacts": [ref], "params": {"case": case_dict()}})
        files = await _published(h, run)
        report = json.loads(files[BENCH][1])
        assert report["wrong"] > 0 and report["right"] > 0 and report["repeat"] == 2
        assert set(report["classes"]) <= {r["class"] for r in report["results"]}
        assert all(r["after"] != r["before"] for r in report["results"])
        assert 0 <= report["slipped"] <= report["wrong"]
    finally:
        await h.stop()

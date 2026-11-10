import os
import shutil
from pathlib import Path

import pytest

from .paper import models_from_env, write_paper


@pytest.mark.live
async def test_a_real_paper_from_the_dropout_package():
    models = models_from_env()
    if models is None or not os.environ.get("WRITING_LIVE_OUT"):
        pytest.skip("needs LOGOS_STAGE_*, LOGOS_REVIEW_* and WRITING_LIVE_OUT")
    if shutil.which("tectonic") is None:
        pytest.skip("needs tectonic; run it in the engine's image")
    out = Path(os.environ["WRITING_LIVE_OUT"])
    record = await write_paper(out, models)
    assert record["phase"] == "published", record["failure"]
    assert (out / "paper.pdf").exists() and (out / "paper.md").exists()

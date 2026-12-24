import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

import pytest

# The tables of the tests are small: more threads only wait for each other. Set before any test
# imports the numeric libraries, which read it once.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "as_in_production: fits the real outlier models and rebuilds in a new process"
    )


@pytest.fixture(autouse=True)
def _light_where_it_is_not_the_subject(request, monkeypatch):
    """Every test that checks a table would fit two outlier models (about a second) and every one
    that verifies a version would start a Python process (about two). Their own tests are marked
    ``as_in_production`` and do so; the others get a plain covariance, a small forest and the same
    rebuild run in this process."""
    if request.node.get_closest_marker("as_in_production"):
        return
    import sklearn.covariance
    import sklearn.ensemble

    from logos_dataset import rebuild

    forest = sklearn.ensemble.IsolationForest

    def plain_covariance(random_state):
        return sklearn.covariance.EmpiricalCovariance()

    def small_forest(n_estimators, random_state):
        return forest(n_estimators=10, random_state=random_state)

    def in_this_process(name, data, sent):
        with tempfile.TemporaryDirectory() as folder, io.StringIO() as printed:
            (Path(folder) / name).write_bytes(data)
            (Path(folder) / rebuild.REQUEST).write_text(json.dumps(sent), encoding="utf-8")
            with contextlib.redirect_stdout(printed):
                rebuild.main(["rebuild", folder])
            return json.loads(printed.getvalue().strip().splitlines()[-1])

    monkeypatch.setattr(sklearn.covariance, "MinCovDet", plain_covariance)
    monkeypatch.setattr(sklearn.ensemble, "IsolationForest", small_forest)
    monkeypatch.setattr(rebuild, "_elsewhere", in_this_process)

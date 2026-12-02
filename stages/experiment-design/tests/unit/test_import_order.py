"""The engine starts from any of its modules: each imports in a fresh interpreter, whatever the
order the server loads them in (a module the plan and the tools both import must not be imported
at the top of either)."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "logos_experiment_design.main",
        "logos_experiment_design.handoff",
        "logos_experiment_design.plan",
        "logos_experiment_design.tools.bank_design",
    ],
)
def test_each_module_imports_first_in_a_fresh_interpreter(module):
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-600:]

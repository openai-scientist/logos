"""The service must start in a fresh interpreter, where no test has already imported its modules."""

import subprocess
import sys


def test_the_service_entry_point_imports_in_a_fresh_interpreter():
    done = subprocess.run(
        [sys.executable, "-c", "import logos_experiment_design.main"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr

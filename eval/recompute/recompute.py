"""Command line of the independent recomputation (the code is the package ``logos_recompute``).

Run:
    uv run --no-project --with statsmodels --with pandas --with scipy python -I \
        eval/recompute/recompute.py --csv FILE --snapshot dataset_snapshot.json \
        --plan analysis_plan.json --lock lock.json --bundle evidence_bundle.json --out report.json

The package reads only pandas, numpy, statsmodels, scipy and the standard library; this file puts
its source folder on the path so that the command needs no install of the workspace.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages" / "recompute" / "src"))

from logos_recompute.core import *  # noqa: E402, F401, F403
from logos_recompute.core import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

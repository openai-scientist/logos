"""Start the worker: ``runner`` or ``python -m logos_runner``."""

from __future__ import annotations

import logging
import sys

from logos_runner.settings import Settings, SettingsError
from logos_runner.worker import Worker, make_client


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = Settings.from_environment()
    except SettingsError as error:
        print(error, file=sys.stderr)
        return 2
    with make_client(settings) as client:
        try:
            Worker(client, settings.workdir).run_forever()
        except KeyboardInterrupt:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

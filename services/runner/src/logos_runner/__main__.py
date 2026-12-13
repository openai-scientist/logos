"""Start the runner: ``logos-runner`` or ``python -m logos_runner``. It runs the jobs of
Platform-stored files with the Platform's service key."""

from __future__ import annotations

import logging
import sys

from logos_exec.sandbox import DockerSandbox, Sandbox

from logos_runner.sandboxd import HttpSandbox
from logos_runner.settings import Settings, SettingsError
from logos_runner.worker import Worker, make_client


def _run(settings: Settings) -> int:
    with make_client(settings) as client:
        try:
            sandbox: Sandbox
            if settings.sandbox_url:
                sandbox = HttpSandbox(settings.sandbox_url, settings.sandbox_key)
            else:
                sandbox = DockerSandbox(
                    image=settings.sandbox_image, runtime=settings.sandbox_runtime
                )
            Worker(client, sandbox).run_concurrently(settings.concurrency)
        except KeyboardInterrupt:
            return 0
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = Settings.from_environment()
    except SettingsError as error:
        print(error, file=sys.stderr)
        return 2
    return _run(settings)


if __name__ == "__main__":
    raise SystemExit(main())

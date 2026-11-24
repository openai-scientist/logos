"""Start the runner: ``logos-runner run`` (also with no sub-command) or ``python -m logos_runner``;
``logos-runner add PATH --name NAME`` registers a file on this machine (local mode only).
``RUNNER_MODE=cloud`` runs the jobs of Platform-stored files with the Platform's service key."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import httpx
from logos_analysis.sandbox import DockerSandbox, Sandbox
from logos_tables.reading import TableError

from logos_runner.datasets import DatasetList
from logos_runner.register import register
from logos_runner.sandboxd import HttpSandbox
from logos_runner.settings import Settings, SettingsError
from logos_runner.worker import Worker, make_client


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="logos-runner")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("run", help="claim and compute jobs until stopped (the default)")
    add = commands.add_parser("add", help="register a data file that stays on this machine")
    add.add_argument("path", type=Path)
    add.add_argument("--name", required=True, help="the dataset's name on the Platform")
    add.add_argument("--dataset-id", help="add the file as a new version of this dataset")
    add.add_argument("--disclosure", choices=("standard", "strict"), default="standard")
    return parser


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
            cloud = settings.mode == "cloud"
            worker = Worker(
                client, None if cloud else DatasetList(settings.home), sandbox, cloud=cloud
            )
            worker.run_concurrently(settings.concurrency)
        except KeyboardInterrupt:
            return 0
    return 0


def _add(settings: Settings, args: argparse.Namespace) -> int:
    try:
        with make_client(settings) as client:
            registered = register(
                client,
                DatasetList(settings.home),
                args.path,
                args.name,
                args.dataset_id,
                args.disclosure,
            )
    except (OSError, TableError) as error:
        print(f"cannot read {args.path}: {error}", file=sys.stderr)
        return 1
    except httpx.HTTPError as error:
        print(f"the Platform refused the registration: {error}", file=sys.stderr)
        return 1
    print(registered.dataset_version_id)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    try:
        settings = Settings.from_environment()
    except SettingsError as error:
        print(error, file=sys.stderr)
        return 2
    if args.command == "add":
        if settings.mode == "cloud":
            print("only a local runner registers a file", file=sys.stderr)
            return 2
        return _add(settings, args)
    return _run(settings)


if __name__ == "__main__":
    raise SystemExit(main())

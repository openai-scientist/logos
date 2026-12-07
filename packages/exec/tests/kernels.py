"""Helpers of the tests: the test-only local kernel, the docker check and the tables."""

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import logos_exec
from logos_exec import DockerKernel
from logos_exec.host import KERNEL_IMAGE, KernelProcess

IMAGE = os.environ.get("KERNEL_IMAGE", KERNEL_IMAGE)
KERNEL = Path(logos_exec.__file__).parent / "kernel.py"


class UnsafeLocalKernel:
    """Tests only: the kernel as a plain local process, with no isolation at all. ``KernelHost``
    accepts it only while pytest runs; it lets the protocol and the disclosure tests run on a
    host without docker."""

    def __init__(self) -> None:
        self.started = 0

    def start(self, name: str) -> tuple[KernelProcess, str]:
        self.started += 1
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        process = subprocess.Popen(
            [sys.executable, str(KERNEL)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        return KernelProcess(process, lambda: None), "unsafe-local"


def docker_ready(image: str = IMAGE) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        found = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


DOCKER = docker_ready()
needs_docker = pytest.mark.skipif(
    not DOCKER, reason=f"sandbox_unavailable: no docker or no {IMAGE} image (task exec:image)"
)


def launcher(kind: str):
    if kind == "docker":
        if not DOCKER:
            pytest.skip(f"sandbox_unavailable: no docker or no {IMAGE} image (task exec:image)")
        return DockerKernel(image=IMAGE)
    return UnsafeLocalKernel()


def parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def people(rows: int = 200, seed: int = 1) -> pd.DataFrame:
    """A small table whose names are distinctive, so a leak of a raw row is easy to find."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "name": [f"person-{i:04d}-zq" for i in range(rows)],
            "age": rng.integers(18, 90, rows),
            "marital": rng.choice(["married", "single", "divorced"], rows),
            "y": rng.choice(["no", "yes"], rows),
        }
    )


def bank(rows: int = 41188, seed: int = 7) -> pd.DataFrame:
    """A table of the bank marketing data's shape: its 21 columns and its 41,188 rows."""
    rng = np.random.default_rng(seed)

    def pick(*levels: str) -> np.ndarray:
        return rng.choice(levels, rows)

    return pd.DataFrame(
        {
            "age": rng.integers(17, 99, rows),
            "job": pick(
                "admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                "self-employed", "services", "student", "technician", "unemployed", "unknown",
            ),
            "marital": pick("married", "single", "divorced", "unknown"),
            "education": pick(
                "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                "professional.course", "university.degree", "unknown",
            ),
            "default": pick("no", "unknown", "yes"),
            "housing": pick("no", "unknown", "yes"),
            "loan": pick("no", "unknown", "yes"),
            "contact": pick("cellular", "telephone"),
            "month": pick("mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
            "day_of_week": pick("mon", "tue", "wed", "thu", "fri"),
            "duration": rng.integers(0, 4918, rows),
            "campaign": rng.integers(1, 56, rows),
            "pdays": rng.choice([999, 3, 6], rows),
            "previous": rng.integers(0, 7, rows),
            "poutcome": pick("failure", "nonexistent", "success"),
            "emp.var.rate": rng.normal(0.08, 1.57, rows).round(1),
            "cons.price.idx": rng.normal(93.58, 0.58, rows).round(3),
            "cons.conf.idx": rng.normal(-40.5, 4.6, rows).round(1),
            "euribor3m": rng.normal(3.62, 1.73, rows).round(3),
            "nr.employed": rng.normal(5167.0, 72.3, rows).round(1),
            "y": pick("no", "yes"),
        }
    )  # fmt: skip

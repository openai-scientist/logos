"""Run a command and write what its processes took: ``python watched.py OUT command ...``. It runs
in an environment of its own that has psutil (``adapters.library``); the command does not see it."""

import json
import subprocess
import sys
import time

import psutil

out, *command = sys.argv[1:]
began = time.perf_counter()
child = subprocess.Popen(command)
top, peak, cpu, samples = psutil.Process(child.pid), 0, {}, 0
while child.poll() is None:
    memory = 0
    try:
        tree = [top, *top.children(recursive=True)]
    except psutil.Error:
        tree = []
    for one in tree:
        try:
            memory += one.memory_info().rss
            spent = one.cpu_times()
            cpu[one.pid] = spent.user + spent.system
        except psutil.Error:
            continue
    peak, samples = max(peak, memory), samples + 1
    time.sleep(0.25)
with open(out, "w", encoding="utf-8") as file:
    json.dump({"seconds": round(time.perf_counter() - began, 2),
               "peak_ram_mb": round(peak / 1e6, 1) if peak else None,
               "cpu_seconds": round(sum(cpu.values()), 1), "samples": samples}, file)  # fmt: skip
sys.exit(child.returncode)

"""Run a Python script of the sandbox in this process instead of a new one.

A new process spends about four seconds loading pandas and scikit-learn before it does anything,
and an Execution flow starts forty of them. The script, its folder, its arguments and its files
are the same; only the interpreter is shared."""

import contextlib
import io
import os
import runpy
import subprocess
import sys
import threading
import traceback
import warnings
from pathlib import Path
from typing import Any

#: one script at a time: the working folder and the standard streams belong to the process
_ONE = threading.RLock()
_new_process = subprocess.run


def run_script(args: list[str], cwd: str | Path) -> subprocess.CompletedProcess[str]:
    """``python <args>`` in ``cwd``: its exit code and what it printed."""
    out, err = io.StringIO(), io.StringIO()
    with _ONE:
        root = str(Path(cwd).resolve())
        argv, path, loaded = sys.argv, list(sys.path), set(sys.modules)
        sys.argv, sys.path = list(args), [root, *path]
        code = 0
        try:
            with (
                contextlib.chdir(root),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
                warnings.catch_warnings(),
            ):
                try:
                    runpy.run_path(args[0], run_name="__main__")
                except SystemExit as done:
                    code = done.code if isinstance(done.code, int) else int(done.code is not None)
                except BaseException:  # noqa: BLE001 - as an interpreter ends on any error
                    traceback.print_exc()
                    code = 1
        finally:
            sys.argv, sys.path = argv, path
            # a module of the folder (``runfn``) belongs to this script only
            for name in set(sys.modules) - loaded:
                file = getattr(sys.modules[name], "__file__", None)
                if file and os.path.abspath(file).startswith(root):
                    del sys.modules[name]
    return subprocess.CompletedProcess(args, code, out.getvalue(), err.getvalue())


def run(args: Any, *, cwd: str | Path | None = None, text: bool = False, **more: Any):
    """Stands in for ``subprocess.run``: a script run by this Python runs here, anything else in a
    process as before."""
    if not (isinstance(args, list) and args[0] == sys.executable and str(args[1]).endswith(".py")):
        return _new_process(args, cwd=cwd, text=text, **more)
    done = run_script([str(a) for a in args[1:]], cwd or Path.cwd())
    if not text:
        done.stdout, done.stderr = done.stdout.encode(), done.stderr.encode()
    return done

"""Run an exploration notebook step with the shared sandbox and disclosure."""

from logos_agent.sandbox import judge

CODE_SECONDS = 300
#: Runs a step of the notebook after the steps it continues, in one namespace: the earlier ones are
#: run again (what is kept is the whole code, so any step is made anew from the rows alone) and
#: only what the new step prints comes back.
STEPS = """import contextlib, io
space = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    exec(compile(open("earlier.py", encoding="utf-8").read(), "earlier.py", "exec"), space)
exec(compile(open("step.py", encoding="utf-8").read(), "step.py", "exec"), space)
"""


async def run_step(sandbox, backend, given, earlier, code, policy):
    """Replay earlier code, execute the next step and check what it may disclose."""
    printed = await sandbox.run_code(
        backend,
        {
            "exploration.parquet": given["table"],
            "earlier.py": earlier.encode("utf-8"),
            "step.py": code.encode("utf-8"),
            "run.py": STEPS.encode("utf-8"),
        },
        "run.py",
        CODE_SECONDS,
    )
    whole = f"{earlier}\n{code}" if earlier else code
    return judge(printed, whole, policy, frozenset(given["words"]))

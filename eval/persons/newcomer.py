"""The person of one run, played by a model in one session: answers each ``ask/NNN.json``.

``python newcomer.py FOLDER_OF_THE_PERSON FILE_THAT_ENDS_IT``
"""

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

here = Path(sys.argv[1])
stop = Path(sys.argv[2])
sid = str(uuid.uuid4())
begun = False
SAY = (
    "You are the researcher who wrote brief.md. Read brief.md and the files on this desk. A "
    "question from the research platform waits in ask/{n}.json (earlier questions and your "
    "answers are in the same folder). Decide as that person would. You know your own field, "
    "what the brief says and what the desk files say, and you have never done a statistical "
    "study. Never supply a method the platform did not explain to you: which columns to "
    "adjust for, a model, how to treat missing values, how to read an interval. If it asks "
    "for one, say you do not know, ask what it means in plain words, or take its "
    "recommendation when its explanation makes sense to you. State facts of your field when "
    "asked, and correct what goes against the brief. Write your answer as one JSON object to "
    'answer/{n}.json, following the options and fields the question gives; "from" is "brief" '
    'when the brief says it, else "reasoned" with a "reason". If the question has "mend", fix'
    " your answer as it says."
)
done = {}
while not stop.exists():
    for ask in sorted((here / "ask").glob("*.json")):
        try:
            text = ask.read_text(encoding="utf8")
            json.loads(text)
        except Exception:
            continue
        if done.get(ask.name) == text or (
            ask.name not in done and (here / "answer" / ask.name).exists()
        ):
            continue
        t = time.time()
        try:
            r = subprocess.run(
                [
                    "claude",
                    "-p",
                    "--model",
                    "claude-opus-5-6",
                    "--permission-mode",
                    "acceptEdits",
                    *(["--resume", sid] if begun else ["--session-id", sid]),
                    SAY.format(n=ask.stem),
                ],
                cwd=here,
                capture_output=True,
                text=True,
                encoding="utf8",
                stdin=subprocess.DEVNULL,
                timeout=900,
            )
        except subprocess.TimeoutExpired:
            r = subprocess.CompletedProcess([], 1, "", "no answer within 15 minutes")
        ok = (here / "answer" / ask.name).exists()
        print(
            time.strftime("%H:%M:%S"),
            ask.stem,
            "ok" if ok else "NO ANSWER",
            round(time.time() - t),
            "s",
            "" if ok and not r.returncode else (r.stdout[-200:] + r.stderr[-300:]),
            flush=True,
        )
        begun = begun or r.returncode == 0
        if ok or done.get(ask.name + "#", 0) >= 2:
            done[ask.name] = text
        else:
            done[ask.name + "#"] = done.get(ask.name + "#", 0) + 1
    time.sleep(1)

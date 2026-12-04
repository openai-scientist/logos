# Logos

An AI research platform. A researcher states a research case; engines turn it into a data card,
evidence-linked hypotheses, an independently reviewed experiment plan, the results of that plan
and a paper, with an AI Principal Investigator making the pipeline decisions the researcher hands
over.

- `CLAUDE.md`: the rules for changing the code, the commands and the architecture.
- The code is the reference for how things work; start from a stage's `engine.py`.

```bash
uv sync --all-packages     # the whole workspace
task test:light            # tests of what you changed
task --list                # every command
```

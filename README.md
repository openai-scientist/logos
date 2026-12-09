# Logos

An AI research platform. A researcher prepares the data in the Dataset Workspace; engines turn a
research case into evidence-linked hypotheses, an independently reviewed experiment plan, the results of that plan
and a paper, with an AI Principal Investigator making the pipeline decisions the researcher hands
over.

- `task --list`: the commands; each `task test:*` says when to run it.
- The code is the reference for how things work; start from a stage's `engine.py`, and for the
  Dataset Workspace from `services/management/src/management/workspace/data` and
  `stages/dataset/src/logos_dataset`.

```bash
uv sync --all-packages     # the whole workspace
task test:light            # tests of what you changed
task --list                # every command
```

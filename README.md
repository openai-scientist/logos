# Logos

An AI research platform. A researcher states a research case; engines turn it into a data card,
evidence-linked hypotheses, an independently reviewed experiment plan, the results of that plan
and a paper, with an AI Principal Investigator making the pipeline decisions the researcher hands
over.

- `docs/architecture.md`: the parts, how a run flows, and how to extend it.
- `docs/testing.md`: which tests run after a change.
- `AGENTS.md`: the rules for changing the code.

```bash
uv sync --all-packages     # the whole workspace
task test:light            # tests of what you changed
task --list                # every command
```

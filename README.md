# Logos

An AI research platform. A researcher works in four Workspaces, each handing its approved result to
the next: Dataset (prepare and explore the data), Question (from the literature to a hypothesis),
Experimental Design (lock one plan per hypothesis) and Execution (run the plans, read the results,
pack them). An agent works in each; the person makes the decisions that change the meaning.

| Folder | Holds |
|---|---|
| `services/management` | The Platform API: identity, projects, datasets, the Workspaces (`src/management/workspace`) and Explore |
| `services/explorer`, `services/papers` | Standalone services: data questions, and paper parsing and retrieval |
| `stages/dataset`, `packages/question`, `packages/design`, `stages/execution` | The core of each Workspace |
| `packages/agent`, `packages/data`, `packages/analysis`, `packages/contract` | Shared: agent turns, the data core, the analysis families, the contract |
| `eval` | The benchmarks |
| `deploy` | Compose stacks, backup and restore |

The code is the reference for how things work; `task --list` shows every command, and each
`task test:*` says when to run it.

```bash
uv sync --all-packages     # the whole workspace
task test:light            # tests of what you changed
task --list                # every command
```

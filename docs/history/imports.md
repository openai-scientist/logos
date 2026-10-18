# History imports

Each original repository was imported with `git subtree add --prefix=<dir> <temp clone> dev`
(no `--squash`), so every original commit keeps its SHA. A merge commit places the tree under the
directory. The tag `import/<repo>` points at the imported `origin/dev` head.

| Repo | Remote URL | Directory | `origin/dev` SHA (tag) | Commits | Imported |
|---|---|---|---|---|---|
| management | https://github.com/capstone-project-beyond8/ai-research-platform-be.git | `services/management` | `07c37868c430ad99276005f371306d9e0f1d8436` (`import/management`) | 267 | 2026-10-18 |
| principal-investigator | https://github.com/openai-scientist/principal-investigator.git | `services/principal-investigator` | `f1072cdae3d2b9d925e11fa5815d477eb9e1bbbd` (`import/principal-investigator`) | 42 | 2026-10-18 |
| idea2hypothesis | https://github.com/openai-scientist/idea2hypothesis.git | `stages/idea2hypothesis` | `427a4f0f1509ce6620f85f94480cd3ee5d7bdb35` (`import/idea2hypothesis`) | 66 | 2026-10-18 |
| experiment-design | https://github.com/openai-scientist/experiment-design.git | `stages/experiment-design` | `e5709d41df7b84973d3e099af21127446f39433b` (`import/experiment-design`) | 161 | 2026-10-18 |

Not imported: the 77 uncommitted files of the local experiment-design clone (the researcher
decides), ignored files (`.env*`, `runs/`), and `ai-research-platform-fe` (outside the monorepo).

## Reading history across the import

Commits before the import use the original paths (for example `src/management/main.py`, not
`services/management/src/management/main.py`).

- One file across the import: `git log --follow -- services/management/src/management/main.py`
  shows only the commits after the import on some git versions. Use the original path on the tag:
  `git log import/management -- src/management/main.py`.
- Any cited SHA resolves directly: `git show 83376e5`.
- To bring a later fix from an old repo: `git subtree pull --prefix=<dir> <clone> dev` (SHAs kept).

## Checks run at import (2026-10-18)

- `git rev-list --count import/<repo>` in logos equals `git rev-list --count origin/dev` in the
  original: 267, 42, 66, 161.
- Every commit SHA cited in `../docs/` and the project memory resolves with `git cat-file -e`
  (17 of 17). The other hex tokens found there are session ids, run ids or a commit of an external
  repository (`5477f0e`, Data Formulator), not commits of these repos.
- Original repos: `git rev-parse origin/dev`, `HEAD` and a hash of `git status --porcelain` are
  identical before and after the import.

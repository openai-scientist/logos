"""The Execution core.

Execution runs what Experimental Design locked, as it was locked, and reads each result by the
rule written before it. The unit it receives is a family: the locked designs of the hypotheses
one input handed on together (or the one design of a question with no hypothesis). Each design
runs on its own; the family is read together once every primary result is frozen, so the
correction for their number (Holm 1979) sees every test at once and no result depends on the
order the runs finished in.

- ``evidence``: what a result's tests are read from (the corrected resampled t of Nadeau &
  Bengio 2003 on folds, the paired bootstrap on the sealed rows, the interval of a registered
  method), and the p-value of any one-sided test of it.
- ``decide``: the tests behind each rule of the standard (beyond zero, beyond the smallest
  difference, within it: Lakens, Scheel & Isager 2018), adjusted within the design and across
  the family, and the conclusion they give.
- ``plan``: what the sandbox runs for each part of the rows.
- ``results``: the typed result of each kind of question, read from the scorer's output.
- ``label``: the level a claim may carry, the lowest of what the design allowed, how the rows
  were used, and the deviations recorded.
- ``package``: the research package: every product of the four Workspaces by its hash, in an
  RO-Crate (Soiland-Reyes et al. 2022) with a Workflow Run Crate's actions (Leo et al. 2024).

Pure: it reads no database and starts no process."""

from pathlib import Path

#: The Skills the assistant of an Execution Workspace reads (seeded into the Skill Registry).
SKILLS = Path(__file__).parent / "skills"

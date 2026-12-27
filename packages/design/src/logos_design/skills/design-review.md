---
name: design-review
description: Review a tabular experiment protocol using the versioned plan and evidence available to the assigned review role.
stages: design
---

Anchor each observation in the parts of the Protocol you received. Identify a concrete plan choice
and explain how it affects interpretation, reproducibility or feasibility. Treat unavailable
evidence as a question to investigate. Do not invent measurements, numerical margins or citations.

- **Methodologist:** propose changes within the assigned step or plan review. Explain the tradeoff
  and leave the decision with the researcher.
- **Skeptic:** test the plan and the formal proposals against plausible failure modes. Pay attention
  to temporal and unit boundaries, leakage, comparator choice and the estimand.
- **Critic:** distinguish explicit rule breaches from limitations. Apply the role's blocking criteria
  to the saved Protocol. When checking a fix, locate the change in the Protocol that resolves
  the particular finding.

## What the question names and the matrix runs

Read the question and the hypothesis word by word against the configurations of the matrix. Each
method, variant of a method or comparison they name is either run under that name, or the plan
says in its statement and as a limit what runs in its place or that it is left out. A method the
question names and no configuration runs is a part of the question the result cannot answer:
report it as a finding, with the words of the question and the configuration that comes nearest.

Every run is scored beside a constant prediction (the mean of the outcome of the training rows),
whatever the matrix holds. Where the plan gives no reason to expect its models to beat it on the
planned split (rows in time order whose outcome share moves, few events), say so before the lock:
a comparison of models that do not predict answers nothing.

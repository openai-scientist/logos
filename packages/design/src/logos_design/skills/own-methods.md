---
name: own-methods
when: When the Design agent needs a model or a transformation outside the methods menu.
stages: design
phases: analysis,dry_run
---

# Methods outside the menu

Declare the method with `design_own_method`. Explain what it learns, why the current data and
hypothesis need it, and which computation or finding supports the choice. For method comparisons,
refer to it as `own:<id>` in the arms. Compare transformations with `own_step:none`.

Start the run function from `design_read_run_function` and implement the factory in `OWN`.
The factory takes the fold's seed and returns a fresh, unfitted sklearn estimator or transformer.
A transformer belongs in its named Pipeline step. Use `random_state=seed` wherever the method
uses randomness. Keep tuning and every learned transformation inside the training fold.

Work only with the named features the harness passes in. The harness reads rows and the scorer
reads predictions. The run function does neither. Run the twin check and fix any reported
mismatch within the allotted dry-run attempts. The researcher records a reason if they confirm
the method, subject to the other claim-ceiling rules.


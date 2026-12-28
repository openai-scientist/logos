---
name: dry-run-fixes
when: When a dry run failed or did not match the plan, or when the researcher asks you to write or change the run function.
stages: design
phases: dry_run
---

# The run function and the dry run

The run function only builds. `build(config_id, seed)` returns an UNFITTED estimator for one
configuration of the matrix. The platform fits it on the training fold alone, asks it for
predictions, and scores them with its own code in another process. Start from the platform's
function (`design_read`, part `run_function`) and change what the plan needs.

## What the function may not do (it is refused before it runs)

- read the data or any file (`open`, `read_csv`, `read_parquet`, `os`, `pathlib`, `pickle`);
- fit anything before it returns: every step that learns from data (imputing, encoding,
  scaling, resampling such as SMOTE, feature selection, tuning) is a step of the estimator.

## What the check compares with the plan

Each configuration's model class; its steps (imputing, encoding, scaling only where the plan
scales); class weights only in the class-weight arm; resampling only in the resampling arm;
tuning only where the plan tunes, with inner splits that follow the outer scheme (time-ordered
splits for data in time order, group splits when units have several rows); and every
`random_state` equal to the seed the platform passes.

## Reading a failed dry run

1. `design_dry_run` gives each configuration's error name and the line of the run function it came
   from; the message is withheld (it may quote a cell).
2. A failure in every configuration points to shared code (imports, the preprocessing); a
   failure in one points to that model or arm.
3. Fix the cause, write the function again (`design_write_run_function`), and call
   `design_dry_run` again.

Where you find no cause for a part that fails, weigh what the plan loses without it against a plan
that does not run, and say which part went and why. A change that hides the failure mends nothing.

"""The value experiment of the Data workspace: three arms, one locked modelling procedure.

The plan is the preregistration whose sha256 ``eval/BENCHMARKS.md`` records. ``task bench:value``
builds and seals the datasets, runs the arms, applies the locked procedure, scores, decides and
reports. No module here imports the system under test."""

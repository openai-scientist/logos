"""The Dataset bench: does a system understand a table, scored on keys frozen by code.

Two keys: the 31 items of six real datasets (``build_key``) and a planted table beside its clean
twin for each public table of the topics (``planted``). The library floor (``run.run_floor``) is
ydata-profiling's alerts, read through one mapping (``mapping``) and scored by ``score``."""

"""The scorer of research packages: integrity gate, six properties, and the software of the run.

A package is ``bench.claims/v1`` (``package.py``): the claims, the evidence chain, the ledger, the
limitations and the text of one run, with the measurements of the run that made it. ``score.py``
grades one package without a model, ``decide.py`` reports a set of runs, ``stats.py`` holds the
exact binomial rules, and ``broken.py`` proves the scorer fails every known broken package
(``task bench:trust -- selftest``). No module here imports the system under test."""

"""A settled research case for requests: every run receives it in ``inputs.params.case``."""

CASE = {
    "version": 1,
    "status": "settled",
    "intent": {"kind": "test", "text": "Decide whether to adopt the new method in production"},
    "problem": {"text": "Does the new method beat the baseline on the held-out data?"},
    "context": "A small team with one GPU and a fixed benchmark.",
    "constraints": ["Use at most 2 GPU hours per experiment"],
}

PARAMS = {"case": CASE}

"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_contract.activity import content_kinds
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

ENGINE_KEY = HYPOTHESIS_HYPOTHESES.split(".")[0]

HYPOTHESES = HYPOTHESIS_HYPOTHESES
EVIDENCE = HYPOTHESIS_EVIDENCE
ARGUMENT_MAP = f"{ENGINE_KEY}.argument_map/v1"

#: Files published for the schemas above (and the file the researcher reviews at the gate).
HYPOTHESES_FILE = "hypotheses.json"
EVIDENCE_FILE = "evidence.json"
ARGUMENT_MAP_FILE = "argument_map.json"

# Activity events (``ctx.emit``): ``<engine key>.<what happened>``.
PROGRESS = f"{ENGINE_KEY}.progress"
WARNING = f"{ENGINE_KEY}.warning"
ADVISORY = f"{ENGINE_KEY}.advisory"
REVIEW_FINDING = f"{ENGINE_KEY}.review.finding"
DECISION = f"{ENGINE_KEY}.decision"
DECISION_USAGE_ASSUMED = f"{ENGINE_KEY}.decision.usage_assumed"
USAGE_ASSUMED = f"{ENGINE_KEY}.usage.assumed"  # the engine client charged unreported usage
GATE_ANSWER = f"{ENGINE_KEY}.gate_answer"
#: Content events (``timeline.py``): what the run found, one type per kind of the contract.
CONTENT = tuple(f"{ENGINE_KEY}.{kind}" for kind in sorted(content_kinds(ENGINE_KEY)))

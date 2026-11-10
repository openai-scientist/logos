from logos_contract.artifacts import Variable
from logos_contract.handoff_dataset import SCALE_OUTSIDE

from logos_dataset.anomalies import column_anomalies


def test_a_scale_with_answers_outside_its_order_says_who_loses_rows():
    flagged = Variable.model_construct(name="Age", flags=[SCALE_OUTSIDE])
    plain = Variable.model_construct(name="Country", flags=[])
    found = column_anomalies([flagged, plain])
    assert [(a["id"], a["kind"], a["columns"]) for a in found] == [
        ("scale_outside:Age", "scale_outside", ["Age"])
    ]
    assert "leaves their rows out" in found[0]["text"]

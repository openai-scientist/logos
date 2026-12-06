import pandas as pd

from logos_dataset.data.sources import SourceInfo
from logos_dataset.data.table_model import evaluate_join


def info(id_, role="primary"):
    return SourceInfo(id=id_, role=role, filename=f"{id_}.csv", sha256="0" * 64, rows=0, columns=0)


def test_validation_source_is_never_joined():
    frame = pd.DataFrame({"id": ["a", "b"]})
    verdict = evaluate_join(frame, frame, info("a"), info("b", "validation"), "id")
    assert not verdict.allowed
    assert verdict.reason == "a validation source is never joined; harmonise it instead"

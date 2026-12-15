"""The question agent's literature search gives each source time for its answers to arrive."""

from management.workspace.question.literature import SearchSettings


def test_a_source_has_longer_than_one_request_to_answer():
    settings = SearchSettings(("openalex",))
    assert settings.literature_source_wait_sec >= settings.literature_timeout_sec

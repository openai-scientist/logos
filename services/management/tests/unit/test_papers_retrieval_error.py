import httpx

from management.papers.client import retrieval_error


def _refused(status, detail):
    request = httpx.Request("POST", "http://papers/retrieve")
    response = httpx.Response(status, json={"detail": detail}, request=request)
    return httpx.HTTPStatusError("refused", request=request, response=response)


def test_a_refused_search_says_what_to_do_instead_of_an_outage():
    reindex = retrieval_error(
        _refused(409, "Unknown embedding version. Reindex this document."), "x"
    )
    assert (reindex.status_code, reindex.code) == (409, "PAPERS_REINDEX_REQUIRED")
    key = retrieval_error(_refused(409, "Save a Hugging Face token to index documents"), "x")
    assert key.code == "EMBEDDING_NOT_CONFIGURED"
    down = retrieval_error(httpx.ConnectError("down"), "Paper service is unavailable")
    assert (down.status_code, down.code, down.message) == (
        502,
        "PAPERS_UNAVAILABLE",
        "Paper service is unavailable",
    )

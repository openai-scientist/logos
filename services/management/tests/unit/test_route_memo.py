"""The route remembered for a shape of path is the one FastAPI would find."""

from uuid import uuid4

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from management.core import route_memo


def _app() -> FastAPI:
    items, api, app = APIRouter(), APIRouter(prefix="/api"), FastAPI()

    @items.get("/items/newest")
    def newest():
        return "newest"

    @items.get("/items/{item}")
    def one(item: str):
        return item

    @items.delete("/items/{item}")
    def gone(item: str):
        return f"deleted {item}"

    api.include_router(items)
    app.include_router(api)
    return app


def test_each_path_reaches_its_own_route_before_and_after_it_is_remembered():
    route_memo.install()
    client = TestClient(_app())
    for _ in range(2):
        for item in (str(uuid4()), str(uuid4()), "7", "blue"):
            assert client.get(f"/api/items/{item}").json() == item
            assert client.delete(f"/api/items/{item}").json() == f"deleted {item}"
        assert client.get("/api/items/newest").json() == "newest"
        assert client.put("/api/items/7").status_code == 405
        assert client.get("/api/items/7/parts").status_code == 404

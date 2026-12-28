"""One reading of whether a data version may be used, and nothing kept is read once its content no
longer matches its hash."""

from __future__ import annotations

import hashlib
import json
import zipfile
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_data.product import ProductDraft, seal_product, sha256

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.projects.models import ProjectFile
from management.workspace import data_use, intake, products, results
from management.workspace.data_use import MOVE, require_usable, use_of
from management.workspace.design import facts
from management.workspace.execution import agent
from management.workspace.execution import service as execution


def test_a_replaced_version_is_still_usable_and_a_withdrawn_one_says_how_to_move():
    replaced = DatasetVersion(status="superseded")
    assert use_of(DatasetVersion(status="active")) == "in_use"
    assert use_of(replaced) == "superseded" and require_usable(replaced, "design") is replaced
    for gone in (None, DatasetVersion(status="withdrawn", status_reason="wrong unit")):
        assert use_of(gone) == "withdrawn"
        with pytest.raises(APIError) as refused:
            require_usable(gone, "question")
        assert MOVE["question"] in refused.value.message
    assert "wrong unit" in refused.value.message


def test_a_publication_changed_after_it_was_made_is_not_read():
    data = {"rows": 10}
    product = seal_product(
        ProductDraft("s/1", {"content_sha256": sha256(data)}), product={"id": "p"}, producer={}
    )
    row = SimpleNamespace(payload={"data": data, "product": product})
    assert products.verified(row) == product
    for changed in ({"data": {"rows": 11}}, {"product": {**product, "producer": {"by": "x"}}}):
        with pytest.raises(APIError) as refused:
            products.verified(SimpleNamespace(payload={**row.payload, **changed}))
        assert refused.value.code == "PRODUCT_INTEGRITY"


async def test_results_kept_are_not_read_once_their_file_changed():
    stored = {"k": b'{"answer": 1}'}

    class Files:
        async def open(self, key):
            yield stored[key]

    data = {"storage_key": "k", "sha256": hashlib.sha256(stored["k"]).hexdigest()}
    row = SimpleNamespace(version=1, payload={"data": data})

    class Db:
        async def scalars(self, _):
            return [row]

    state = SimpleNamespace(file_store=Files())
    assert await results.read_kept(state, Db(), uuid4(), 1) == {"answer": 1}
    stored["k"] = b'{"answer": 2}'
    with pytest.raises(APIError) as refused:
        await results.read_kept(state, Db(), uuid4(), 1)
    assert refused.value.code == "PRODUCT_INTEGRITY"


async def test_a_plan_is_not_decided_on_data_that_no_longer_match_its_hash(monkeypatch):
    allowed = []

    async def use(_db, _project, version):
        allowed.append(version)

    monkeypatch.setattr(data_use, "ensure_publication_use", use)
    version = DatasetVersion(status="active", kind="published", sha256="a" * 64)

    class Db:
        async def get(self, *_args, **_kwargs):
            return version

    plan = SimpleNamespace(publication_id=str(uuid4()), clean_sha256="a" * 64)
    await facts.lock_publication(Db(), uuid4(), plan)
    assert allowed == [version]
    version.sha256 = "b" * 64
    with pytest.raises(APIError) as refused:
        await facts.lock_publication(Db(), uuid4(), plan)
    assert refused.value.code == "PRODUCT_INTEGRITY"


async def test_a_document_is_read_only_in_the_version_that_was_chosen():
    project, chosen = uuid4(), "a" * 64
    file = ProjectFile(
        id=uuid4(), project_id=project, kind="pdf", sha256=chosen, original_filename="codes.pdf"
    )

    class Db:
        async def get(self, *_args):
            return file

    asked = intake.QuestionIntake(mode="dsw", documents=[{"file_id": file.id, "sha256": chosen}])
    approved = await intake.snapshot(Db(), project, asked)
    assert [d["sha256"] for d in approved["documents"]] == [chosen]
    await intake.check_documents(Db(), project, approved)
    file.sha256 = "b" * 64
    for read in (
        lambda: intake.snapshot(Db(), project, asked),  # when the Run is asked for
        lambda: intake.check_documents(Db(), project, approved),  # when the Link is accepted
    ):
        with pytest.raises(APIError) as refused:
            await read()
        assert refused.value.code == "DOCUMENT_CHANGED"


async def test_data_withdrawn_after_a_run_are_no_longer_usable(monkeypatch):
    async def use(*_args):
        return None

    monkeypatch.setattr(data_use, "ensure_publication_use", use)
    version = DatasetVersion(status="active", kind="published", sha256="a" * 64)

    class Db:
        async def get(self, model, *_args, **_kwargs):
            return version if model is DatasetVersion else SimpleNamespace(project_id=uuid4())

    ids = {k: str(uuid4()) for k in ("workspace_id", "publication_id")}
    family = SimpleNamespace(data={**ids, "clean_sha256": "a" * 64})
    state = SimpleNamespace(family=family, done={("d", "development"): {"result": {}}})
    assert await agent.data_usable(Db(), state) is True
    version.status = "withdrawn"
    assert await agent.data_usable(Db(), state) is False


async def test_a_package_of_withdrawn_data_is_still_handed_out_and_says_so():
    version = DatasetVersion(status="active", status_reason=None)
    products = [{"stage": "data", "ref": {"publication_id": str(uuid4())}}]
    made = {"files": {"products.json": json.dumps(products)}}

    async def get(*_args):
        return version

    async def handed_out():
        note = await execution.withdrawn_note(SimpleNamespace(get=get), made)
        with zipfile.ZipFile(await execution.zipped(None, made, note)) as z:
            return {name.partition("/")[2]: z.read(name).decode() for name in z.namelist()}

    assert await handed_out() == made["files"]
    version.status, version.status_reason = "withdrawn", "wrong unit"
    marked = await handed_out()
    assert "wrong unit" in marked.pop("DATA-WITHDRAWN.txt") and marked == made["files"]

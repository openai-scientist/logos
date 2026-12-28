import hashlib

import boto3
import pytest
from moto import mock_aws

from management.core.config import Settings
from management.infra.file_store import build_file_store

ENDPOINT = "https://test-account.r2.cloudflarestorage.com"
BUCKET = "platform-files"
R2_SETTINGS = {
    "storage_backend": "r2",
    "r2_account_id": "test-account",
    "r2_bucket": BUCKET,
    "r2_access_key_id": "key-id",
    "r2_secret_access_key": "secret",
}


async def _chunks(*parts: bytes):
    for part in parts:
        yield part


@pytest.fixture
def r2_store(monkeypatch):
    # Makes the S3 double answer for the R2 endpoint instead of only for AWS hosts.
    monkeypatch.setenv("MOTO_S3_CUSTOM_ENDPOINTS", ENDPOINT)
    with mock_aws():
        boto3.client(
            "s3",
            endpoint_url=ENDPOINT,
            aws_access_key_id="key-id",
            aws_secret_access_key="secret",
            # The double only creates a bucket without a location in this region.
            region_name="us-east-1",
        ).create_bucket(Bucket=BUCKET)
        yield build_file_store(Settings(_env_file=None, **R2_SETTINGS))


@pytest.mark.asyncio
async def test_r2_store_rejects_a_key_outside_its_root(r2_store) -> None:
    with pytest.raises(ValueError):
        await r2_store.put("../outside.csv", _chunks(b"x"))


@pytest.mark.asyncio
async def test_r2_store_gives_a_file_back_and_never_overwrites_it(r2_store) -> None:
    async def read(key: str) -> bytes:
        return b"".join([chunk async for chunk in r2_store.open(key)])

    key = "projects/a/files/b/original.pdf"
    stored = await r2_store.put(key, _chunks(b"first ", b"body"))
    assert stored.size_bytes == 10
    assert stored.sha256 == hashlib.sha256(b"first body").hexdigest()
    assert await r2_store.exists(key) and await read(key) == b"first body"

    with pytest.raises(FileExistsError):
        await r2_store.put(key, _chunks(b"replaced"))
    assert await read(key) == b"first body"

    await r2_store.delete(key)
    assert not await r2_store.exists(key)
    with pytest.raises(FileNotFoundError):
        await read(key)

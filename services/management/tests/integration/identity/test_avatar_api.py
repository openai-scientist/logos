import pytest
from sqlalchemy import select

from management.audit.models import AuditEvent
from tests.helpers.harness import Harness
from tests.helpers.identity import AUTH, login, mutation_headers, upload

USERS = "/api/v1/users"

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 32
GIF = b"GIF89a" + b"\x00" * 32
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


def stored_avatars(tmp_path) -> list[str]:
    root = tmp_path / "storage" / "users"
    return sorted(path.name for path in root.rglob("*") if path.is_file())


@pytest.mark.asyncio
async def test_upload_serve_replace_and_delete(harness: Harness, tmp_path) -> None:
    async with harness.client() as client, harness.client() as other:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        await login(harness, other, uid="other", email="other@example.com")
        assert session["user"]["avatar_url"] is None
        user_id = session["user"]["id"]

        urls = []
        for content, content_type, extension in (
            (PNG, "image/png", ".png"),
            (JPEG, "image/jpeg", ".jpg"),
            (WEBP, "image/webp", ".webp"),
        ):
            uploaded = await upload(client, session, content)
            assert uploaded.status_code == 200, uploaded.text
            url = uploaded.json()["data"]["avatar_url"]
            assert url.startswith(f"{USERS}/{user_id}/avatar?v=")
            assert (await client.get(f"{AUTH}/me")).json()["data"]["user"]["avatar_url"] == url
            # Any signed-in user may load it.
            served = await other.get(url)
            assert served.status_code == 200
            assert served.content == content
            assert served.headers["content-type"] == content_type
            assert served.headers["x-content-type-options"] == "nosniff"
            assert served.headers["content-disposition"] == "inline"
            assert served.headers["content-security-policy"] == "default-src 'none'; sandbox"
            assert served.headers["cache-control"] == "private, max-age=31536000, immutable"
            # Only the current versioned URL may be kept; any other is checked every time.
            for stale in (url.split("?")[0], *urls):
                again = await other.get(stale)
                assert again.content == content
                assert again.headers["cache-control"] == "private, no-cache"
            # Replacing leaves exactly the new image in the store.
            stored = stored_avatars(tmp_path)
            assert len(stored) == 1 and stored[0].endswith(extension)
            urls.append(url)
        assert len(set(urls)) == 3

        removed = await client.delete(
            f"{AUTH}/me/avatar", headers=mutation_headers(session["csrf_token"])
        )
        assert removed.status_code == 200, removed.text
        assert removed.json()["data"]["avatar_url"] is None
        assert stored_avatars(tmp_path) == []
        assert (await client.get(urls[-1])).status_code == 404
        again = await client.delete(
            f"{AUTH}/me/avatar", headers=mutation_headers(session["csrf_token"])
        )
        assert again.status_code == 200

    async with harness.factory() as db:
        actions = (
            await db.scalars(
                select(AuditEvent.action)
                .where(AuditEvent.action.like("user.avatar_%"))
                .order_by(AuditEvent.created_at, AuditEvent.id)
            )
        ).all()
    assert sorted(actions) == ["user.avatar_removed"] + ["user.avatar_updated"] * 3


@pytest.mark.asyncio
async def test_only_real_images_within_the_limit_are_stored(harness: Harness, tmp_path) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        for content in (b"just some text", SVG, GIF, b"", b"RIFF\x24\x00\x00\x00WAVEfmt "):
            refused = await upload(client, session, content)
            assert refused.status_code == 415, refused.text
            assert refused.json()["error"]["code"] == "UNSUPPORTED_IMAGE_TYPE"
        assert stored_avatars(tmp_path) == []

        # Above the general 1 MiB body limit, below the avatar limit.
        fits = await upload(client, session, PNG + b"\x00" * (3 * 1024 * 1024))
        assert fits.status_code == 200, fits.text
        too_big = await upload(client, session, PNG + b"\x00" * (5 * 1024 * 1024))
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "REQUEST_BODY_TOO_LARGE"
        assert len(stored_avatars(tmp_path)) == 1

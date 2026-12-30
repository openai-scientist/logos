import pytest

from tests.helpers.harness import Harness
from tests.helpers.identity import login, upload

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
GIF = b"GIF89a" + b"\x00" * 32
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


def stored_avatars(tmp_path) -> list[str]:
    root = tmp_path / "storage" / "users"
    return sorted(path.name for path in root.rglob("*") if path.is_file())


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

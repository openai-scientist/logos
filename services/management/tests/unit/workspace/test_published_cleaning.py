"""A published version is read as it was verified, also once the suite of checks moved on."""

from types import SimpleNamespace

from logos_data.objects import Verification
from logos_dataset.cleaning import Cleaning

from management.workspace.data.service import PublishedCleaning


def clean(name, recipe="r1", tier1="t1"):
    return SimpleNamespace(id=name, recipe_sha256=recipe, tier1_sha256=tier1)


def head(monkeypatch, now, versions, verified):
    record = SimpleNamespace(
        items=lambda kind: (
            [SimpleNamespace(clean_version=v) for v in verified] if kind is Verification else []
        )
    )
    monkeypatch.setattr(Cleaning, "head", lambda self: now)
    monkeypatch.setattr(Cleaning, "versions", lambda self: versions)
    work = PublishedCleaning.__new__(PublishedCleaning)
    work.record = record
    return work.head()


def test_the_verified_version_of_the_same_recipe_is_the_one_read(monkeypatch):
    earlier, now = clean("under-suite-1"), clean("under-suite-2")
    assert head(monkeypatch, now, [earlier, now], ["under-suite-1"]) is earlier


def test_a_version_verified_now_is_kept(monkeypatch):
    earlier, now = clean("under-suite-1"), clean("under-suite-2")
    found = head(monkeypatch, now, [earlier, now], ["under-suite-1", "under-suite-2"])
    assert found is now


def test_the_verification_of_other_steps_or_data_says_nothing(monkeypatch):
    now = clean("now")
    others = [clean("other-steps", recipe="r2"), clean("other-data", tier1="t2")]
    assert head(monkeypatch, now, [*others, now], ["other-steps", "other-data"]) is now

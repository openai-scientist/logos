"""Fetch real Hub metadata for a resource. Nothing is downloaded and nothing is guessed."""

import base64
import re
from collections.abc import Callable
from datetime import UTC, datetime

from logos_experiment_design.agents.resources.github import GitHubClient, GitHubUnavailable
from logos_experiment_design.agents.resources.hf import HFClient, HFUnavailable
from logos_experiment_design.agents.resources.models import Resource
from logos_experiment_design.agents.resources.pypi import (
    PyPIClient,
    PyPIUnavailable,
    parse_package,
)
from logos_experiment_design.agents.resources.zenodo import ZenodoClient, ZenodoUnavailable

_HUB = "https://huggingface.co"
_GITHUB_REPO = re.compile(r"^https://github\.com/([^/\s]+)/([^/\s#?]+)")
_ZENODO_RECORD = re.compile(r"10\.5281/zenodo\.(\d+)|zenodo\.org/records?/(\d+)", re.IGNORECASE)
_GITHUB_LINK = re.compile(r"https://github\.com/[^\s)\]>\"'<]+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_USAGE_CHARS = 2000
_GITHUB_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_GITHUB_RESERVED = {
    "orgs",
    "topics",
    "users",
    "settings",
    "marketplace",
    "features",
    "collections",
    "sponsors",
}


def _github_repo(url: str) -> tuple[str, str] | None:
    match = _GITHUB_REPO.match(url)
    if match is None:
        return None
    owner, name = match[1], match[2].removesuffix(".git")
    if owner.casefold() in _GITHUB_RESERVED:
        return None
    for part in (owner, name):
        if part in {".", ".."} or not _GITHUB_NAME.match(part):
            return None
    return owner, name


def acquire(
    resource: Resource,
    hf: HFClient,
    now: Callable[[], datetime],
    github: GitHubClient | None = None,
    zenodo: ZenodoClient | None = None,
    pypi: PyPIClient | None = None,
) -> Resource:
    record = _ZENODO_RECORD.search(resource.source_url or "")
    if record is not None:
        if zenodo is None:
            return resource
        return _acquire_zenodo(resource, zenodo, now, record[1] or record[2])
    repo_id = resource.hf_repo_id or (resource.name if resource.origin == "hf_hub" else None)
    if repo_id is None:
        package = parse_package(resource.package)
        if package is not None and pypi is not None:
            return _acquire_pypi(resource, pypi, now, *package)
        repo = _github_repo(resource.source_url or "")
        if repo is None or github is None:
            return resource
        return _acquire_github(resource, github, now, *repo)
    is_model = resource.kind == "baseline"
    try:
        info = hf.model_info(repo_id) if is_model else hf.dataset_info(repo_id)
    except HFUnavailable as exc:
        return resource.model_copy(
            update={"reasons": [*resource.reasons, f"Hub unavailable: {exc}"]}
        )
    if info is None:
        return resource.model_copy(
            update={
                "status": "not_found",
                "reasons": [*resource.reasons, f"Hub repository '{repo_id}' not found"],
            }
        )
    card = info.get("cardData")
    card = card if isinstance(card, dict) else {}
    license_ = card.get("license")
    if isinstance(license_, list):  # the Hub allows a list of licenses
        license_ = ", ".join(x for x in license_ if isinstance(x, str)) or None
    if not isinstance(license_, str) or not license_:
        license_ = _tag_license(info)
    revision = info.get("sha")
    reasons = list(resource.reasons)
    usage = None
    needs_license = not isinstance(license_, str) and resource.license is None
    if (needs_license or is_model) and isinstance(revision, str) and revision:
        try:
            readme = hf.readme(repo_id, revision, is_model=is_model)
        except HFUnavailable as exc:
            readme = None
            reasons.append(f"Hub README unavailable: {exc}")
        if readme:
            if is_model:
                usage = _usage_excerpt(readme)
            if needs_license:
                license_, note = _readme_license(readme, github)
                if note:
                    reasons.append(note)
    size = info.get("usedStorage")
    splits = _split_names(card)
    path = f"/{repo_id}" if is_model else f"/datasets/{repo_id}"
    moment = now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return resource.model_copy(
        update={
            "revision": revision if isinstance(revision, str) and revision else None,
            "license": license_ if isinstance(license_, str) else resource.license,
            "splits": splits or resource.splits,
            "size_bytes": size if isinstance(size, int) and not isinstance(size, bool) else None,
            "retrieved_at": moment,
            "source_url": f"{_HUB}{path}",
            "usage": usage or resource.usage,
            "reasons": reasons,
        }
    )


def _tag_license(info: dict) -> str | None:
    tags = info.get("tags")
    for tag in tags if isinstance(tags, list) else []:
        if isinstance(tag, str) and tag.startswith("license:") and tag[len("license:") :].strip():
            return tag[len("license:") :].strip()
    return None


def _readme_license(readme: str, github: GitHubClient | None) -> tuple[str | None, str | None]:
    """The license of the one GitHub repository the README links, with the reason to record."""
    repos = {
        (repo[0].casefold(), repo[1].casefold()): repo
        for link in _GITHUB_LINK.findall(readme)
        if (repo := _github_repo(link)) is not None
    }
    if github is None or len(repos) != 1:
        return None, None
    owner, name = next(iter(repos.values()))
    try:
        body = github.repo(owner, name)
    except GitHubUnavailable as exc:
        return None, f"GitHub unavailable: {exc}"
    license_ = body.get("license") if body else None
    spdx = license_.get("spdx_id") if isinstance(license_, dict) else None
    if isinstance(spdx, str) and spdx and spdx != "NOASSERTION":
        return spdx, f"license taken from GitHub {owner}/{name}"
    if not isinstance(license_, dict):
        return None, None
    # No SPDX id (live run 9: facebookresearch/contriever is CC BY-NC 4.0 text): name the license
    # by the first line of its file.
    try:
        title = _license_title(github.license(owner, name))
    except GitHubUnavailable as exc:
        return None, f"GitHub unavailable: {exc}"
    if title is None:
        return None, None
    return title, f"license taken from the LICENSE file of GitHub {owner}/{name}"


def _license_title(body: dict | None) -> str | None:
    content = body.get("content") if body else None
    if not isinstance(content, str):
        return None
    try:
        text = base64.b64decode(content).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first[:80] or None


def _usage_excerpt(readme: str) -> str | None:
    """The text under the first heading that contains "Usage", up to the next heading of the
    same or higher level."""
    level = 0
    lines: list[str] = []
    fenced = False
    for line in readme.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading and level and len(heading[1]) <= level:
            break
        if heading and not level and "usage" in heading[2].casefold():
            level = len(heading[1])
        elif level:
            lines.append(line)
    text = "\n".join(lines).strip()
    return text[:_USAGE_CHARS] if text else None


def _split_names(card: dict) -> list[str]:
    declared = card.get("dataset_info")
    entries = declared if isinstance(declared, list) else [declared]
    names: dict[str, None] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for split in entry.get("splits") or []:
            if isinstance(split, dict) and isinstance(split.get("name"), str):
                names[split["name"]] = None
    return list(names)


def _acquire_github(
    resource: Resource, github: GitHubClient, now: Callable[[], datetime], owner: str, name: str
) -> Resource:
    try:
        repo = github.repo(owner, name)
        if repo is None:
            return resource.model_copy(
                update={
                    "status": "not_found",
                    "reasons": [*resource.reasons, f"GitHub repository '{owner}/{name}' not found"],
                }
            )
        release = github.latest_release(owner, name)
        tag = release.get("tag_name") if release else None
        ref = tag if isinstance(tag, str) and tag else repo.get("default_branch")
        commit = github.commit(owner, name, ref) if isinstance(ref, str) and ref else None
        revision = commit.get("sha") if commit else None
    except GitHubUnavailable as exc:
        return resource.model_copy(
            update={"reasons": [*resource.reasons, f"GitHub unavailable: {exc}"]}
        )
    license_ = repo.get("license")
    spdx = license_.get("spdx_id") if isinstance(license_, dict) else None
    moment = now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return resource.model_copy(
        update={
            "revision": revision if isinstance(revision, str) and revision else None,
            "license": spdx
            if isinstance(spdx, str) and spdx != "NOASSERTION"
            else resource.license,
            "retrieved_at": moment,
        }
    )


def _acquire_zenodo(
    resource: Resource, zenodo: ZenodoClient, now: Callable[[], datetime], record_id: str
) -> Resource:
    try:
        record = zenodo.record(record_id)
    except ZenodoUnavailable as exc:
        return resource.model_copy(
            update={"reasons": [*resource.reasons, f"Zenodo unavailable: {exc}"]}
        )
    if record is None:
        return resource.model_copy(
            update={
                "status": "not_found",
                "reasons": [*resource.reasons, f"Zenodo record '{record_id}' not found"],
            }
        )
    metadata = record.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    doi, version = record.get("doi"), metadata.get("version")
    # A concept DOI redirects to its latest version: pin the record actually returned.
    returned = record.get("id")
    if isinstance(returned, int | str) and not isinstance(returned, bool) and str(returned):
        record_id = str(returned)
    revision = f"zenodo:{record_id}"
    details = [f"{label} {value}" for label, value in (("doi", doi), ("version", version)) if value]
    if details:
        revision += " (" + ", ".join(details) + ")"
    license_ = metadata.get("license")
    license_id = license_.get("id") if isinstance(license_, dict) else None
    checksums = [
        f"{f['key']} {f['checksum']}"
        for f in record.get("files") or []
        if isinstance(f, dict) and isinstance(f.get("key"), str) and f.get("checksum")
    ]
    # Resource has no checksum field for a record's files; the notes carry them.
    notes = [f"Zenodo file checksums: {'; '.join(checksums)}"] if checksums else []
    return resource.model_copy(
        update={
            "revision": revision,
            "license": license_id
            if isinstance(license_id, str) and license_id
            else resource.license,
            "retrieved_at": now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_url": f"https://zenodo.org/records/{record_id}",
            "reasons": [*resource.reasons, *notes],
        }
    )


def _acquire_pypi(
    resource: Resource,
    pypi: PyPIClient,
    now: Callable[[], datetime],
    name: str,
    version: str | None,
) -> Resource:
    try:
        body = pypi.project(name, version)
    except PyPIUnavailable as exc:
        return resource.model_copy(
            update={"reasons": [*resource.reasons, f"PyPI unavailable: {exc}"]}
        )
    info = body.get("info") if body else None
    if not isinstance(info, dict):
        wanted = f"{name}=={version}" if version else name
        return resource.model_copy(
            update={
                "status": "not_found",
                "reasons": [
                    *resource.reasons,
                    f"needs evidence: PyPI package '{wanted}' not found",
                ],
            }
        )
    found = info.get("version")
    urls = info.get("project_urls")
    urls = urls if isinstance(urls, dict) else {}
    url = next(
        (urls[k] for k in ("Source", "Repository", "Homepage") if isinstance(urls.get(k), str)),
        info.get("package_url"),
    )
    return resource.model_copy(
        update={
            "revision": found if isinstance(found, str) and found else None,
            "license": _pypi_license(info) or resource.license,
            "retrieved_at": now().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_url": url if isinstance(url, str) and url else resource.source_url,
            "package": str(info.get("name") or name),
        }
    )


def _pypi_license(info: dict) -> str | None:
    expression, text = info.get("license_expression"), info.get("license")
    if isinstance(expression, str) and expression.strip():
        return expression.strip()
    classifiers = [
        c.rpartition("::")[2].strip()
        for c in info.get("classifiers") or []
        if isinstance(c, str) and c.startswith("License ::")
    ]
    if classifiers:
        return classifiers[-1]
    # ``license`` is free text on old projects; a whole license body is not an identifier.
    if isinstance(text, str) and 0 < len(text.strip()) <= 60 and "\n" not in text.strip():
        return text.strip()
    return None

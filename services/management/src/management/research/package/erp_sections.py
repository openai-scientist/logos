"""The sections of the experiment result package as a run holds them: which version of each is in
force, and whether it is current, stale, under reassessment or missing, with the reason.

Pure: it reads the handoffs of the stage runs, oldest first. A version of a section is the sha256
its stage published; a section is stale when a section it was built from has since changed or is
being redone."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from logos_contract.erp import (
    DESIGN,
    PROTOCOL,
    RESEARCH_TREE,
    SECTION_OWNERS,
    execution_contents,
    section_key,
)

from management.research.package.common import LOCK, RESULT

#: The sections a run may rightly end without.
OPTIONAL = frozenset({RESEARCH_TREE})
TITLES = {
    "data_intelligence": ("Data intelligence", "Hiểu biết về dữ liệu"),
    "provenance": ("Data provenance", "Nguồn gốc dữ liệu"),
    "scientific_foundation": ("Scientific foundation", "Nền tảng khoa học"),
    "protocol": ("Protocol", "Đề cương đã khóa"),
    "design": ("Study design", "Thiết kế nghiên cứu"),
    "results": ("Results", "Kết quả"),
    "figures": ("Figures", "Hình"),
    "research_tree": ("Research tree", "Cây nghiên cứu"),
    "quality": ("Quality", "Chất lượng"),
}
STAGE_NAMES = {
    "dataset": ("Dataset", "Dữ liệu"),
    "hypothesis": ("Hypothesis", "Giả thuyết"),
    "experiment_design": ("Experiment design", "Thiết kế thí nghiệm"),
    "execution": ("Execution", "Thực thi"),
}
_SAID = {
    "working": (
        "the {stage} stage is working and has not handed it over",
        "giai đoạn {stage} đang chạy và chưa bàn giao",
    ),
    "not_yet": (
        "the {stage} stage has not handed it over",
        "giai đoạn {stage} chưa bàn giao",
    ),
    "not_published": (
        "the accepted {stage} work holds no such section: it was made before the stage "
        "published it, or the stage could not build it",
        "kết quả {stage} đã nhận không có phần này: được tạo trước khi giai đoạn công bố phần "
        "này, hoặc giai đoạn không dựng được",
    ),
    "redoing": (
        "the {stage} stage was sent back and is reassessing it",
        "giai đoạn {stage} bị gửi trả và đang đánh giá lại",
    ),
    "withdrawn": (
        "the {stage} work that held it was sent back and no new version was accepted",
        "kết quả {stage} chứa phần này đã bị gửi trả và chưa có phiên bản mới được nhận",
    ),
    "changed": (
        "it was built on an earlier version of {upstream}, which has since changed",
        "phần này dựa trên phiên bản cũ của {upstream}, nay đã đổi",
    ),
    "waits": (
        "it was built on {upstream}, which is {state}",
        "phần này dựa trên {upstream}, hiện {state}",
    ),
    "locked": (
        "The protocol was locked before this change, so the deviation and amendment rules "
        "apply: the sealed results are not recomputed, and each claim is read with this "
        "deviation.",
        "Đề cương đã khóa trước thay đổi này nên áp dụng quy tắc sai lệch và sửa đổi: kết quả "
        "niêm phong không được tính lại, và mỗi kết luận phải đọc kèm sai lệch này.",
    ),
    "change": (
        "{section} changed at the {stage} stage (round {iteration}): {what}",
        "{section} thay đổi ở giai đoạn {stage} (vòng {iteration}): {what}",
    ),
    "content": ("its content", "nội dung"),
    "basis": ("what it was built from", "căn cứ dựng phần này"),
}
STATE_WORDS = {
    "present": ("current", "hiện hành"),
    "stale": ("stale", "đã cũ"),
    "under_reassessment": ("under reassessment", "đang được đánh giá lại"),
    "missing": ("missing", "còn thiếu"),
}


def pick(pair: tuple[str, str], language: str) -> str:
    return pair[1] if language == "vi" else pair[0]


def _say(key: str, language: str, **slots: object) -> str:
    return pick(_SAID[key], language).format(**slots)


def title_of(key: str, language: str) -> str:
    return pick(TITLES[key], language)


@dataclass(frozen=True)
class Handoff:
    """What one accepted or superseded stage run handed over: its objects by schema id."""

    stage: str
    iteration: int
    accepted: bool
    objects: Mapping[str, Any]


@dataclass
class _Version:
    sha256: str
    built_from: dict[str, str]
    content: dict[str, Any] | None
    iteration: int
    accepted: bool


@dataclass
class Section:
    key: str
    state: str = "missing"
    reason: str = ""
    version: int = 0
    sha256: str | None = None
    content: dict[str, Any] | None = None
    change_note: str = ""
    deviation: str = ""
    built_from: dict[str, str] = field(default_factory=dict)


def _published(handoff: Handoff) -> dict[str, _Version]:
    """The sections the stage of ``handoff`` owns, as its objects hold them."""
    found: dict[str, _Version] = {}
    for schema, body in handoff.objects.items():
        if not isinstance(body, Mapping):
            continue
        result = schema == RESULT
        refs = body.get("sections" if result else "erp_sections") or []
        contents = execution_contents(body) if result else {}
        for ref in refs:
            key = ref.get("key")
            if SECTION_OWNERS.get(key) != handoff.stage:
                continue
            found[key] = _Version(
                str(ref["sha256"]),
                dict(ref.get("built_from") or {}),
                contents.get(key) if result else ref.get("content"),
                handoff.iteration,
                handoff.accepted,
            )
    return found


def _what_changed(old: _Version, new: _Version, language: str) -> str:
    before, after = old.content, new.content
    if before is None or after is None:
        return _say("content", language)
    names = sorted(k for k in {*before, *after} if before.get(k) != after.get(k))
    return ", ".join(n.replace("_", " ") for n in names) or _say("basis", language)


def sections(
    handoffs: Sequence[Handoff], working: Collection[str], language: str = "en"
) -> tuple[list[Section], int, list[str]]:
    """Every section with its state, the version of the package and the change notes, oldest
    first. ``handoffs`` are in the order the stage runs were made; ``working`` names the stages
    with a run that has not handed over yet."""
    versions: dict[str, list[_Version]] = {key: [] for key in SECTION_OWNERS}
    notes: list[str] = []
    package_version = 1
    for handoff in handoffs:
        changed = False
        for key, new in _published(handoff).items():
            held = versions[key]
            if held and held[-1].sha256 == new.sha256:
                held[-1] = new
                continue
            if held:
                changed = True
                notes.append(
                    _say(
                        "change",
                        language,
                        section=title_of(key, language),
                        stage=pick(STAGE_NAMES[handoff.stage], language),
                        iteration=handoff.iteration,
                        what=_what_changed(held[-1], new, language),
                    )
                )
            held.append(new)
        package_version += changed

    found: dict[str, Section] = {}
    for key, owner in SECTION_OWNERS.items():
        stage = pick(STAGE_NAMES[owner], language)
        section = found[key] = Section(key)
        held = versions[key]
        if not held:
            accepted = any(h.stage == owner and h.accepted for h in handoffs)
            why = "working" if owner in working else "not_published" if accepted else "not_yet"
            section.reason = _say(why, language, stage=stage)
            continue
        current = held[-1]
        section.version, section.sha256 = len(held), current.sha256
        section.content, section.built_from = current.content, current.built_from
        if len(held) > 1:
            section.change_note = _what_changed(held[-2], current, language)
        if owner in working:
            section.state = "under_reassessment"
            section.reason = _say("redoing", language, stage=stage)
        elif not current.accepted:
            section.state = "under_reassessment"
            section.reason = _say("withdrawn", language, stage=stage)
        else:
            section.state = "present"

    # sections stand in the order a run builds them, so an upstream state is final when read
    for key, section in found.items():
        if section.state != "present":
            continue
        for name, sha256 in section.built_from.items():
            kind, _, other = name.partition(":")
            upstream = found.get(other) if kind == "section" else None
            if upstream is None or upstream.key == key:
                continue
            title = title_of(upstream.key, language)
            if upstream.sha256 != sha256:
                section.state = "stale"
                section.reason = _say("changed", language, upstream=title)
            elif upstream.state != "present":
                section.state = "stale"
                state = pick(STATE_WORDS[upstream.state], language)
                section.reason = _say("waits", language, upstream=title, state=state)
            if section.state == "stale":
                break

    if any(LOCK in h.objects for h in handoffs):
        read = {section_key(k) for k in (PROTOCOL, DESIGN)}
        for key, section in found.items():
            after_lock = key in (PROTOCOL, DESIGN) or read & {*section.built_from}
            if section.state == "stale" and after_lock:
                section.deviation = _say("locked", language)
    return list(found.values()), package_version, notes


def is_complete(found: Sequence[Section]) -> bool:
    return all(s.state == "present" or (s.key in OPTIONAL and s.state == "missing") for s in found)

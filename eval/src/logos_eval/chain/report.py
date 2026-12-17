"""The stability summary of a chain run, printed in the terminal.

For each Workspace: how many repeats ended in a package (with Wilson's 95% interval and pass^k),
their time, tokens and cost, the server faults while they ran, whether repeats on the same input
made the same product, and why the others did not end. Then whether the chain held together: the
final package names, by hash, what each Workspace handed on. Everything is read from the run
folder; nothing is asked of the platform."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from logos_eval.chain.legs import NAMES, STAGES

Json = dict[str, Any]

OK = ("package",)
#: how each ending reads, and its status (good, warning, serious, critical)
ENDINGS = {
    "package": "ra gói",
    "submitted": "đã nộp",
    "no_package": "không ra gói",
    "stopped": "bị chặn",
    "timeout": "quá giờ",
    "crashed": "hỏng",
    "provider_down": "model không trả lời",
}


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return None


def _get(value: Any, *keys: Any) -> Any:
    for key in keys:
        if isinstance(value, dict):
            value = value.get(key)
        elif isinstance(value, list) and isinstance(key, int) and -len(value) <= key < len(value):
            value = value[key]
        else:
            return None
    return value


def _when(text: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(text) if text else None
    except ValueError:
        return None


def _seconds(block: Json) -> float | None:
    start, end = _when(block.get("started")), _when(block.get("finished"))
    return (end - start).total_seconds() if start and end else None


def _dur(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    if seconds < 90:
        return f"{seconds:.0f} giây"
    if seconds < 5400:
        return f"{seconds / 60:.1f} phút"
    return f"{seconds / 3600:.1f} giờ"


def _tokens(n: float | None) -> str:
    if n is None:
        return "–"
    if n >= 1e6:
        return f"{n / 1e6:.2f} M"
    if n >= 1e3:
        return f"{n / 1e3:.0f} k"
    return f"{n:.0f}"


def _short(sha: str | None) -> str:
    return f"{sha[:12]}…" if sha else "–"


def wilson(hits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The 95% interval of a share by Wilson's score: honest at small n, never outside [0, 1]."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def pass_k(hits: int, n: int, k: int) -> float | None:
    """The chance that k repeats drawn from these n all end in a package (τ-bench's pass^k)."""
    if k > n or n == 0:
        return None
    return math.comb(hits, k) / math.comb(n, k)


# ---- reading the run folder --------------------------------------------------------------------


def repeats(folder: Path, stage: str) -> list[Json]:
    """Each repeat of a stage that has a run block, in order, with what it left."""
    found = []
    paths = sorted(
        (folder / stage).glob("*/run.json"), key=lambda p: (len(p.parent.name), p.parent.name)
    )
    for path in paths:
        name = path.parent.name
        if not name.isdigit():
            continue
        where = path.parent
        block = _read(path) or {}
        found.append(
            {
                "name": name,
                "where": where,
                "block": block,
                "outcome": block.get("outcome") or "–",
                "seconds": _seconds(block),
                "result": _read(where / "result.json") or {},
                "cost": _read(where / "cost.json") or {},
                "faults": _read(where / "faults.json") or {},
                "error": _read(where / "error.json"),
                "calls": _read(where / "calls.json") or {},
            }
        )
    return found


def _product(stage: str, leg: Json) -> str | None:
    """A fingerprint of what a repeat made, to see whether repeats of the same input agree."""
    where, result = leg["where"], leg["result"]
    if stage == "data":
        return _get(result, "baton", "published", "output_sha256")
    if stage == "question":
        text = _get(result, "baton", "question")
        return hashlib.sha256(text.encode()).hexdigest() if text else None
    if stage == "design":
        return _get(_read(where / "design.json"), "plan_hash")
    if stage == "execution":
        reading = _get(_read(where / "state.json"), "reading", "readings") or []
        values = [
            (_get(r, "member"), _get(r, "decision", "estimate"), _get(r, "decision", "conclusion"))
            for r in reading
        ]
        return hashlib.sha256(json.dumps(values).encode()).hexdigest() if values else None
    return None


def _product_text(stage: str, leg: Json) -> str:
    where, result = leg["where"], leg["result"]
    if stage == "data":
        b = _get(result, "baton", "published") or {}
        return f"{b.get('row_count', '–')} dòng, {len(b.get('column_names') or [])} cột"
    if stage == "question":
        return _get(result, "baton", "question") or "–"
    if stage == "design":
        d = _read(where / "design.json") or {}
        dec = d.get("decisions") or {}
        metric = dec.get("primary_metric") or "–"
        return f"{dec.get('level', '–')} · {metric} · SESOI {dec.get('sesoi', '–')}"
    if stage == "execution":
        reading = _get(_read(where / "state.json"), "reading", "readings") or []
        if not reading:
            return "–"
        r = reading[0]
        est = _get(r, "decision", "estimate")
        return f"{r.get('level', '–')} · {_get(r, 'decision', 'text') or '–'}" + (
            f" · ước lượng {est:.4f}" if isinstance(est, (int, float)) else ""
        )
    return "–"


# ---- pieces of the page --------------------------------------------------------------------------


def checks(
    folder: Path, batons: dict[str, Json | None], stages: dict[str, list[Json]]
) -> list[tuple[str, bool | None, str]]:
    """(what, held, detail): None when the run did not get far enough to tell."""
    found: list[tuple[str, bool | None, str]] = []
    data, question = batons.get("data"), batons.get("question")
    design, execution = batons.get("design"), batons.get("execution")
    leg = next(
        (x for x in stages.get("execution", []) if x["name"] == _get(execution, "from_repeat")),
        None,
    )
    contents = _read(leg["where"] / "contents.json") if leg else None
    trace = {p.get("stage"): p for p in _get(contents, "trace", "products") or []}

    published = _get(data, "published", "sha256")
    found.append(
        (
            "Gói cuối dẫn đúng bản dữ liệu Data đã công bố",
            None if not trace else trace.get("data", {}).get("sha256") == published,
            f"công bố {_short(published)} · "
            f"trong gói {_short(trace.get('data', {}).get('sha256'))}",
        )
    )
    q_leg = next(
        (x for x in stages.get("design", []) if x["name"] == _get(design, "from_repeat")), None
    )
    received = _get(q_leg, "result", "received", "object_id") if q_leg else None
    found.append(
        (
            "Gói cuối dẫn đúng câu hỏi mà Design đã nhận",
            None
            if not (trace and received)
            else _get(trace, "question", "ref", "object_id") == received,
            f"Design nhận {received or '–'} · "
            f"trong gói {_get(trace, 'question', 'ref', 'object_id') or '–'}",
        )
    )
    lock = _get(design, "lock_hash")
    found.append(
        (
            "Gói cuối dẫn đúng bản kế hoạch đã khoá",
            None if not (trace and lock) else trace.get("design", {}).get("sha256") == lock,
            f"khoá {_short(lock)} · trong gói {_short(trace.get('design', {}).get('sha256'))}",
        )
    )
    archive = leg["where"] / "research-package.zip" if leg else None
    if archive and archive.is_file():
        held, detail = _sums(archive)
        found.append(("Mọi tệp trong gói khớp SHA256SUMS của nó", held, detail))
    else:
        found.append(("Mọi tệp trong gói khớp SHA256SUMS của nó", None, "chưa có tệp zip"))
    carried = (
        _get(question, "data", "handoff", "limitations")
        or _get(data, "handoff", "limitations")
        or []
    )
    in_package = " ".join(str(x.get("text")) for x in _get(contents, "limitations") or [])
    if carried and contents:
        kept = [x for x in carried if str(x.get("text")) in in_package]
        found.append(
            (
                "Giới hạn Data ghi ra được mang tới gói cuối",
                len(kept) == len(carried),
                f"{len(kept)}/{len(carried)} giới hạn của Data có trong gói",
            )
        )
    later = [x for x in stages.get("execution", []) if x["name"] != _get(execution, "from_repeat")]
    if later and design and design.get("level") == "confirmation":
        relabelled = [
            x
            for x in later
            if all(
                _get(r, "level") == "exploration"
                for r in _get(_read(x["where"] / "state.json"), "reading", "readings") or []
            )
        ]
        found.append(
            (
                "Mở phần niêm phong lần hai bị hạ xuống thăm dò",
                len(relabelled) == len(later),
                f"{len(relabelled)}/{len(later)} lần sau chỉ được đọc như thăm dò",
            )
        )
    elif later:
        found.append(
            (
                "Mở phần niêm phong lần hai bị hạ xuống thăm dò",
                None,
                "bản khoá là thăm dò nên không có niêm phong để mở lại",
            )
        )
    return found


def _sums(archive: Path) -> tuple[bool, str]:
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        top = next((n for n in names if n.endswith("SHA256SUMS")), None)
        if top is None:
            return False, "gói không có SHA256SUMS"
        prefix = top[: -len("SHA256SUMS")]
        wrong, listed = [], 0
        for line in io.TextIOWrapper(z.open(top), encoding="utf-8"):
            if not line.strip():
                continue
            digest, name = line.strip().split(maxsplit=1)
            name = name.lstrip("*")
            listed += 1
            try:
                if hashlib.sha256(z.read(prefix + name)).hexdigest() != digest:
                    wrong.append(name)
            except KeyError:
                wrong.append(name)
    return not wrong, f"{listed - len(wrong)}/{listed} tệp khớp" + (
        f"; sai: {', '.join(wrong[:4])}" if wrong else ""
    )


def _why(leg: Json) -> tuple[str, str]:
    stopped = leg["result"].get("stopped") or {}
    refused = (leg["result"].get("refusals") or [None])[-1]
    why = stopped.get("why") or _get(leg["error"], "said") or refused or "không ghi lý do"
    at = stopped.get("step") or ", ".join(_get(leg["error"], "at") or []) or "–"
    with contextlib.suppress(ValueError, TypeError, AttributeError):
        why = json.loads(why).get("message") or why
    return at, str(why)[:300]


def _clock(leg: Json) -> str:
    """Start and end on the local clock."""
    start, end = _when(leg["block"].get("started")), _when(leg["block"].get("finished"))
    if not (start and end):
        return "–"
    return f"{start.astimezone():%H:%M:%S}–{end.astimezone():%H:%M:%S}"


def _split(leg: Json) -> str:
    """Where the time of a repeat went: before the agent's turns, the turns (the model, the tools,
    the wait for the person), after them."""
    turns = leg["block"].get("turns") or []
    if not turns or leg["seconds"] is None:
        return ""
    first = min(float(t.get("t_request") or 0) for t in turns)
    last = max(float(t.get("t_finished") or 0) for t in turns)
    agent = sum(float(t.get("t_finished") or 0) - float(t.get("t_request") or 0) for t in turns)
    tools = sum(float(x.get("seconds") or 0) for t in turns for x in t.get("tools") or [])
    human = sum(float(t.get("wait_human_s") or 0) for t in turns)
    model = max(agent - tools - human, 0)
    return (
        f"trước agent {_dur(first)} · agent {_dur(agent)} ({len(turns)} lượt: model {_dur(model)},"
        f" công cụ {_dur(tools)}, chờ người {_dur(human)}) · sau agent "
        f"{_dur(max(leg['seconds'] - last, 0))}"
    )


def _package_features(archive: Path) -> set[str] | None:
    if not archive.is_file():
        return None
    found: set[str] = set()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if "/plans/" in f"/{name}" and name.endswith(".json"):
                found |= set(_get(json.loads(z.read(name)), "features") or [])
    return found


def _carried(column: str, features: set[str]) -> str | None:
    """'có' when the column itself is used; 'chỉ cờ' when only a flag made from it is."""
    if column in features:
        return "có"
    if any(f.startswith(f"{column}__") for f in features):
        return "chỉ cờ"
    return None


#: how many signals of each kind, strongest first, the headline counts
TOP = 3


def signals(
    folder: Path, batons: dict[str, Json | None], verdicts: list | None = None
) -> list[str]:
    """Where each signal the Data stage measured on the open rows is lost on its way to the model.

    A signal is a column the Data stage found associated with the outcome (its leakage reference,
    adjusted p < .05) on the rows it may read. Data's state is read from the handoff frozen at
    publication, the one the next Workspaces read, not the live one. Each Workspace carries the
    column on, or the trace names what stopped it. Numbers (AUC) and categories (Cramér's V) are
    ranked apart: the two scales do not compare. Nothing here reads the data or the sealed rows."""

    def at(stage: str) -> Path | str:
        """The repeat whose package was handed on, or why there is none."""
        name = _get(batons, stage, "from_repeat")
        if name:
            return folder / stage / str(name)
        return "chưa ra gói" if (folder / stage).is_dir() else "chưa tới"

    data = at("data")
    if isinstance(data, str):
        return [f"  chưa có: Data {data}"]
    reference = next(
        (f for f in _read(data / "findings.json") or [] if f.get("kind") == "leakage_reference"),
        None,
    )
    columns = _get(reference, "statistics", "columns") or {}
    frozen = _read(data / "handoff.json") or {}
    if not columns or not frozen:
        return ["  chưa có: gói Data không có phép đo liên hệ với kết quả"]
    forbidden = {
        column: _get(c, "value", "why") or "bị cấm"
        for c in frozen.get("constraints") or []
        if c.get("kind") == "forbidden_column"
        for column in c.get("columns") or []
    }
    open_timing = {q.get("column") for q in frozen.get("open_questions") or [] if q.get("column")}

    question = at("question")
    q = None if isinstance(question, str) else _read(question / "handoff.json")
    asked = set(_get(q, "question", "targets", "predictors") or []) if q else None
    design = at("design")
    protocol = None if isinstance(design, str) else _get(_read(design / "design.json"), "protocol")
    draft = False
    if protocol is None:
        # no design handed on: the last draft still shows whether the signals reached it
        drafts = sorted((folder / "design").glob("*/before_submit.json"))
        protocol = _get(_read(drafts[-1]), "protocol") if drafts else None
        draft = protocol is not None
    used = set(protocol.get("features") or []) if protocol else None
    seen = {c.get("name"): c for c in _get(protocol, "data", "columns") or []}
    execution = at("execution")
    model = (
        None
        if isinstance(execution, str)
        else _package_features(execution / "research-package.zip")
    )

    def missing(stage: Path | str) -> str:
        return stage if isinstance(stage, str) else "không ra gói"

    rows = []
    for column, block in columns.items():
        values = block.get("values") or {}
        p = values.get("p_adjusted")
        if p is None or p >= 0.05 or values.get("value") is None:
            continue
        auc = values.get("effect") == "auc"
        shown = (
            f"AUC {max(values['value'], 1 - values['value']):.2f}"
            if auc
            else f"V {values['value']:.2f}"
        )
        steps: list[str] = []
        if column in forbidden:
            steps.append(f"cấm: {forbidden[column]}")
        elif column in open_timing:
            steps.append("thời điểm để ngỏ")
        else:
            steps.append("chuyển")
        lost = steps[0] != "chuyển"
        if asked is None:
            steps.append(missing(question))
        else:
            steps.append("–" if lost else "có" if column in asked else "không chọn")
            lost = lost or column not in asked
        if used is None:
            steps.append(missing(design))
        else:
            facts = seen.get(column) or {}
            carried = _carried(column, used)
            why = (
                "thời điểm để ngỏ"
                if facts.get("timing_open")
                else "đo sau kết quả"
                if facts.get("measured_after_outcome")
                else "bị cấm"
                if facts.get("forbidden")
                else "không đưa vào"
            )
            mark = carried and f"{carried} (nháp)" if draft else carried
            steps.append(mark or ("–" if lost else why))
            lost = lost or carried != "có"
        if model is None:
            steps.append(missing(execution))
        else:
            steps.append(_carried(column, model) or ("–" if lost else "mất"))
        strength = max(values["value"], 1 - values["value"]) if auc else values["value"]
        within = (block.get("within_order") or {}).get("median")
        inside = "–" if within is None else f"{within:.2f}"
        rows.append((auc, strength, column, shown, steps, inside))
    rows.sort(key=lambda r: (not r[0], -r[1]))

    out = [
        f"  {'#':>2} {'cột':<16} {'độ mạnh':<9} {'trong khối':<10} {'Data':<24} {'Question':<11} "
        f"{'Design':<17} Execution"
    ]
    for rank, (_, _, column, shown, steps, inside) in enumerate(rows, 1):
        out.append(
            f"  {rank:>2} {column:<16} {shown:<9} {inside:<10} {steps[0][:24]:<24} "
            f"{steps[1]:<11} {steps[2]:<17} {steps[3]}"
        )
    usable = [r for r in rows if not r[4][0].startswith("cấm")]
    numbers = [r for r in usable if r[0]]
    categories = [r for r in usable if not r[0]]
    for label, group in (
        (f"{TOP} cột số mạnh nhất (AUC)", numbers[:TOP]),
        (f"{TOP} cột phân loại mạnh nhất (V)", categories[:TOP]),
        ("tất cả", usable),
    ):
        reached = sum(r[4][3] == "có" for r in group)
        flags = sum(r[4][3] == "chỉ cờ" for r in group)
        out.append(
            f"  tín hiệu không bị cấm vào tới model, {label}: "
            + (
                f"{reached}/{len(group)}" + (f" (thêm {flags} chỉ qua cờ)" if flags else "")
                if model is not None
                else f"chưa biết (Execution {missing(execution)})"
            )
        )
    if verdicts is not None:
        # the invariant the trace holds the chain to: no signal the data stage measured and did
        # not forbid is lost on the way to the model (a flag in its place counts as lost)
        lost = [r[2] for r in usable if r[4][3] != "có"]
        verdicts.append(
            (
                "Mọi tín hiệu Data đo được và không cấm đều vào tới model",
                None if model is None else not lost,
                f"{len(usable) - len(lost)}/{len(usable)}"
                + (f" · mất: {', '.join(lost)}" if lost and model is not None else ""),
            )
        )
    out.append(
        "  cột số xếp theo AUC, rồi cột phân loại theo V: hai thang khác nhau, không so chéo"
    )
    out.append(
        "  trong khối: trung vị độ mạnh đo lại trong 5 khối dòng liền nhau theo thứ tự tệp; "
        "gần 0.50 (AUC) hay 0.00 (V) là cột chỉ đánh dấu thời điểm, model chấm trên khối sau "
        "không dùng được"
    )
    return out


def lines(folder: Path) -> list[str]:
    head = _read(folder / "run.json") or {}
    stages = {s: repeats(folder, s) for s in STAGES}
    batons = {s: _read(folder / s / "baton.json") for s in STAGES}
    fake = bool(head.get("fake"))
    out = [
        f"chuỗi {folder.name} · model {'giả' if fake else head.get('model')} · "
        f"dữ liệu {head.get('data')} · commit {(head.get('commit') or '')[:9]}",
        "",
    ]
    out.append(
        f"{'Workspace':<10} {'ra gói':>7} {'95% Wilson':>11} {'pass^k':>7} {'trung vị':>10} "
        f"{'nhanh–chậm':>17} {'token/lần':>10} {'USD':>7}  sản phẩm      lỗi server"
    )
    for stage in STAGES:
        legs = stages[stage]
        if not legs:
            continue
        n, hits = len(legs), sum(leg["outcome"] in OK for leg in legs)
        low, high = wilson(hits, n)
        pk = pass_k(hits, n, n)
        times = [leg["seconds"] for leg in legs if leg["seconds"] is not None]
        tokens = [
            (leg["cost"].get("input") or 0) + (leg["cost"].get("output") or 0)
            for leg in legs
            if leg["cost"].get("input") is not None
        ]
        usd = sum(leg["cost"].get("usd") or 0 for leg in legs)
        faults = Counter()
        for leg in legs:
            for key in ("http_5xx", "deadlock", "traceback"):
                faults[key] += leg["faults"].get(key) or 0
            faults["khởi động lại"] += bool(leg["faults"].get("restarted"))
            faults["log không đọc được"] += leg["faults"].get("read") is False
        products = [_product(stage, leg) for leg in legs if leg["outcome"] in OK]
        distinct = len({p for p in products if p})
        agree = (
            "–"
            if not products
            else "1 lần"
            if len(products) == 1
            else "giống nhau"
            if distinct == 1
            else f"{distinct} khác nhau"
        )
        span = f"{_dur(min(times))}–{_dur(max(times))}" if times else "–"
        out.append(
            f"{NAMES[stage]:<10} {f'{hits}/{n}':>7} {f'{low:.0%}–{high:.0%}':>11} "
            f"{'–' if pk is None else f'{pk:.2f}':>7} "
            f"{_dur(statistics.median(times) if times else None):>10} {span:>17} "
            f"{_tokens(statistics.median(tokens) if tokens else None):>10} "
            f"{'0' if fake else f'{usd:.2f}':>7}  {agree:<13} "
            f"{', '.join(f'{k} {v}' for k, v in faults.items() if v) or 'không'}"
        )
    for stage in STAGES:
        for leg in stages[stage]:
            out.append(
                f"  {NAMES[stage]} {leg['name']}: {ENDINGS.get(leg['outcome'], leg['outcome'])}"
                f" · {_clock(leg)} · {_dur(leg['seconds'])} · {_product_text(stage, leg)}"
            )
            if split := _split(leg):
                out.append(f"      {split}")
            if stage == "design":
                design = _read(folder / stage / leg["name"] / "result.json") or {}
                if agent := design.get("agent"):
                    moves = ", ".join(agent["phases"]) or "–"
                    out.append(
                        f"      {design.get('mode', 'agent')}: {agent['turns']} lượt, "
                        f"{agent['decisions']} quyết định ({agent['approved']} đã duyệt), "
                        f"{agent['own_methods']} phương pháp riêng · {moves}"
                    )
                elif design.get("mode") == "prefilled":
                    out.append("      prefilled")
            if leg["outcome"] not in OK:
                at, why = _why(leg)
                out.append(f"      ở {at}: {why}")
    out += ["", "Thời gian theo chuỗi (lần đã chuyền gói của mỗi Workspace)"]
    total = 0.0
    for stage in STAGES:
        chosen = _get(batons, stage, "from_repeat")
        leg = next((x for x in stages[stage] if x["name"] == chosen), None)
        if leg is None:
            out.append(f"  {NAMES[stage]:<10} –")
            continue
        seconds = leg["seconds"] or 0
        lock = _read(folder / "design" / "lock" / "run.json") if stage == "design" else None
        extra = _seconds(lock) if lock else None
        total += seconds + (extra or 0)
        note = f" + PM khoá {_dur(extra)}" if extra else ""
        out.append(f"  {NAMES[stage]:<10} lần {chosen}: {_dur(seconds)}{note} · {_clock(leg)}")
    out.append(f"  {'tổng':<10} {_dur(total)}")
    out += ["", "Dấu vết tín hiệu (Data đo trên phần mở; mỗi Workspace mang tiếp hay làm mất)"]
    kept: list = []
    out += signals(folder, batons, kept)
    out += ["", "Chuỗi có giữ nguyên vẹn không"]
    for what, held, detail in [*checks(folder, batons, stages), *kept]:
        mark = "chưa rõ" if held is None else ("giữ" if held else "GÃY")
        out.append(f"  [{mark}] {what} · {detail}")
    stop = head.get("stopped_at")
    out += [
        "",
        "đi hết bốn Workspace"
        if not stop and batons.get("execution")
        else f"dừng ở {stop}: {_get(_read(folder / stop / 'stop.json'), 'why')}"
        if stop
        else "chưa xong",
    ]
    return out


def show(folder: Path) -> str:
    text = "\n".join(lines(folder))
    (folder / "summary.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    return text

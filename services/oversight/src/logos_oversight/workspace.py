"""The artifacts of one consultation, fetched from the Platform only when the agent reads them."""

import hashlib
import json
import re
from typing import Any

import httpx
from logos_contract import ConsultArtifact
from logos_contract.artifacts import PROJECT_VIEWS, ProjectViews
from logos_contract.handoff import HANDOFF_SCHEMAS, EvidenceBundle, HandoffObject, NextStepKind
from logos_contract.paths import SERVICE_KEY_HEADER
from pydantic import ValidationError

from logos_oversight.ledger import ALPHA, ledger_lines

PAGE = 8_000
_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


def locator_item_id(locator: str) -> str | None:
    """The item id of an `item:<id>[/field]` locator; None for any other locator."""
    kind, _, rest = locator.partition(":")
    if kind != "item" or not rest:
        return None
    return rest.split("/", 1)[0]


def is_fix(finding: dict) -> bool:
    """Engines always write the kind of a finding (the contract model defaults it to fix)."""
    return finding.get("kind") == "fix"


class ArtifactError(RuntimeError):
    pass


class Workspace:
    def __init__(
        self,
        refs: list[ConsultArtifact],
        service_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        current_stage_run: str | None = None,
        alpha: float = ALPHA,
    ):
        self.refs = {r.artifact_id: r for r in refs}
        #: The stage run the consultation is about; artifacts of other runs are history.
        self.current_stage_run = current_stage_run
        self.service_key = service_key
        #: The level the e-value ledger is held against.
        self.alpha = alpha
        self.transport = transport
        self._cache: dict[str, str] = {}
        self.read_ids: set[str] = set()

    def catalog(self) -> str:
        if not self.refs:
            return "(no artifacts)"
        lines = []
        for r in self.refs.values():
            size = f", {r.size_bytes} bytes" if r.size_bytes is not None else ""
            attempt = ""
            if self.current_stage_run and r.stage_run_id:
                attempt = (
                    ", current attempt"
                    if r.stage_run_id == self.current_stage_run
                    else ", earlier attempt"
                )
            lines.append(
                f"- {r.artifact_id}: {r.schema_id} v{r.version}, role={r.role}, "
                f"stage={r.stage_key or '-'}{attempt}{size}"
            )
        return "\n".join(lines)

    async def text(self, artifact_id: str) -> str:
        if artifact_id in self._cache:
            return self._cache[artifact_id]
        ref = self.refs.get(artifact_id)
        if ref is None:
            raise ArtifactError(f"unknown artifact {artifact_id!r}; see list_artifacts")
        async with httpx.AsyncClient(timeout=60, transport=self.transport) as client:
            try:
                response = await client.get(
                    ref.download_url, headers={SERVICE_KEY_HEADER: self.service_key}
                )
            except httpx.HTTPError as exc:
                raise ArtifactError(f"download of {artifact_id} failed") from exc
        if response.status_code != 200:
            raise ArtifactError(f"download of {artifact_id} failed: HTTP {response.status_code}")
        if hashlib.sha256(response.content).hexdigest() != ref.sha256.lower():
            raise ArtifactError(f"artifact {artifact_id} failed its sha256 check")
        try:
            text = response.content.decode("utf-8")
        except UnicodeDecodeError:
            text = f"[binary artifact, {len(response.content)} bytes]"
        self._cache[artifact_id] = text
        return text

    async def json(self, artifact_id: str) -> Any:
        try:
            return json.loads(await self.text(artifact_id))
        except ValueError:
            return None

    async def read(self, artifact_id: str, section: str | None = None, offset: int = 0) -> str:
        """What `read_artifact` returns: an overview, one section, or one page of text."""
        ref = self.refs.get(artifact_id)
        text = await self.text(artifact_id)
        self.read_ids.add(artifact_id)
        doc = await self.json(artifact_id) if text.lstrip().startswith(("{", "[")) else None
        name = ref.schema_id.split("/")[0]
        if name == "hypothesis.hypotheses" and isinstance(doc, dict):
            return _hypotheses(doc, section)
        if name == "review.findings" and isinstance(doc, dict):
            return _findings(doc)
        if name == "evidence.records" and isinstance(doc, dict) and not section:
            docs, unreadable = await self.all_evidence_records()
            every = [r for d in docs for r in d.get("records") or [] if isinstance(r, dict)]
            return _records(
                doc, ledger_lines(every, self.alpha, unreadable), await self.next_step()
            )
        if name == "experiment_design.plan" and isinstance(doc, dict) and not section:
            body = json.dumps(doc, indent=1, ensure_ascii=False)
            head = f"Top-level keys: {_keys_with_sizes(doc)}\n"
            return _analysis_roles(doc) + head + _page(body, offset)
        if isinstance(doc, dict) and section:
            if section not in doc:
                return f"No key {section!r}. Keys: {', '.join(doc)}"
            return _page(json.dumps(doc[section], indent=1, ensure_ascii=False), offset)
        if doc is not None:
            body = json.dumps(doc, indent=1, ensure_ascii=False)
            head = f"Top-level keys: {_keys_with_sizes(doc)}\n" if isinstance(doc, dict) else ""
            return head + _page(body, offset)
        return _markdown(text, section, offset)

    # -- facts the guards need --------------------------------------------------------

    def _find(self, schema_id: str) -> ConsultArtifact | None:
        """The newest artifact of the catalogue with this schema (any stage, any attempt): a
        hand-off object is immutable, so a later version replaces an earlier one."""
        found = [
            r for r in self.refs.values() if r.schema_id.split("/")[0] == schema_id.split("/")[0]
        ]
        return max(found, key=lambda r: r.version) if found else None

    async def handoff[T: HandoffObject](self, model: type[T]) -> T | None:
        """The newest hand-off object of this type; None when the catalogue has none or its file
        is not a valid object (the briefing then says the facts are missing)."""
        ref = self._find(HANDOFF_SCHEMAS[model])
        doc = await self.json(ref.artifact_id) if ref else None
        try:
            return model.model_validate(doc) if isinstance(doc, dict) else None
        except ValidationError:
            return None

    async def project_views(self) -> ProjectViews | None:
        """The project views the Platform attached; None when none, or unreadable ones."""
        ref = self._find(PROJECT_VIEWS)
        doc = await self.json(ref.artifact_id) if ref else None
        try:
            return ProjectViews.model_validate(doc) if isinstance(doc, dict) else None
        except ValidationError:
            return None

    async def next_step(self) -> NextStepKind | None:
        """The next step the evidence bundle computed; None without a bundle or a step."""
        bundle = await self.handoff(EvidenceBundle)
        return bundle.next_step if bundle else None

    async def ids_of(self, artifact_id: str) -> list[str]:
        doc = await self.json(artifact_id)
        if isinstance(doc, dict) and isinstance(doc.get("hypotheses"), list):
            return [str(h.get("id")) for h in doc["hypotheses"] if isinstance(h, dict)]
        return []

    async def current_ids(self, stage_key: str | None) -> list[str]:
        """Item ids of the latest primary artifact of the current attempt, in order."""
        latest = self._latest([r for r in self.refs.values() if r.role == "primary"], stage_key)
        return list(dict.fromkeys(await self.ids_of(latest.artifact_id))) if latest else []

    async def review_findings(self, stage_key: str | None) -> list[dict]:
        """Findings of the latest review of the current attempt; empty without a review."""
        doc = await self._latest_review(stage_key)
        findings = doc.get("findings") if isinstance(doc, dict) else None
        return [f for f in findings or [] if isinstance(f, dict) and f.get("finding_id")]

    async def evidence_records(self, stage_key: str | None) -> dict | None:
        """The latest `evidence.records` artifact of the current attempt; None without one."""
        latest = self._latest(
            [r for r in self.refs.values() if r.schema_id.startswith("evidence.records/")],
            stage_key,
        )
        doc = await self.json(latest.artifact_id) if latest else None
        return doc if isinstance(doc, dict) else None

    async def all_evidence_records(self) -> tuple[list[dict], int]:
        """Every readable `evidence.records` artifact of the catalogue, in catalogue order, and
        how many could not be read. An unreadable one (the download fails, or the text is not
        UTF-8, not JSON or not an object) is skipped and counted: a record it holds is then
        unknown, never a failed close."""
        found = []
        unreadable = 0
        for r in self.refs.values():
            if not r.schema_id.startswith("evidence.records/"):
                continue
            try:
                doc = await self.json(r.artifact_id)
            except ArtifactError:
                doc = None
            if isinstance(doc, dict):
                found.append(doc)
            else:
                unreadable += 1
        return found, unreadable

    async def cards(self) -> dict[str, dict]:
        """Every evidence card of the catalogue, by card_id. A card is found by structure: an
        object with `card_id` and `abstract` inside a top-level `cards` list of an artifact."""
        found: dict[str, dict] = {}
        for r in self.refs.values():
            try:
                doc = await self.json(r.artifact_id)
            except ArtifactError:
                continue  # the agent sees an unreadable artifact when it reads it
            for card in (doc.get("cards") if isinstance(doc, dict) else None) or []:
                if isinstance(card, dict) and card.get("card_id") and "abstract" in card:
                    found.setdefault(str(card["card_id"]), card)
        return found

    async def blocking(self, stage_key: str | None) -> tuple[bool, dict[str, set[str]]] | None:
        """Blocking findings of the latest review: (whole artifact blocked, id -> finding ids).

        A blocking finding anchored to ``item:<id>`` blocks that id only; any other
        blocking finding of kind ``fix`` blocks the whole artifact (one that needs evidence or
        a tool travels as a known risk: revising cannot fix it). ``None`` when there is no review.
        """
        doc = await self._latest_review(stage_key)
        if not isinstance(doc, dict):
            return None
        whole, ids = False, {}
        for finding in doc.get("findings") or []:
            if not isinstance(finding, dict) or finding.get("severity") != "blocking":
                continue
            locator = str((finding.get("anchor") or {}).get("locator") or "")
            if item_id := locator_item_id(locator):
                hypothesis = item_id
                ids.setdefault(hypothesis, set())
                if finding.get("finding_id"):
                    ids[hypothesis].add(str(finding["finding_id"]))
            elif is_fix(finding):
                whole = True
        return whole, ids

    async def blocked(self, stage_key: str | None) -> tuple[bool, set[str]] | None:
        """Like `blocking`, without the finding ids."""
        found = await self.blocking(stage_key)
        return None if found is None else (found[0], set(found[1]))

    async def review_status(self, stage_key: str | None) -> str | None:
        """What the latest review blocks, for the briefing; None without a review or when an
        artifact cannot be read (the agent can still read them itself). A review that did not run
        to its end says so first: no finding then is not a clean stage."""
        blocks = await self._review_blocks(stage_key)
        doc = await self._latest_review_or_none(stage_key)
        why = doc.get("incomplete") if isinstance(doc, dict) else None
        if not why:
            return blocks
        line = (
            f"Latest independent review: NOT DONE ({why}). Findings below are only those it "
            "reached; no finding is not evidence that the stage is clean."
        )
        return f"{line}\n{blocks}" if blocks else line

    async def _latest_review_or_none(self, stage_key: str | None):
        try:
            return await self._latest_review(stage_key)
        except ArtifactError:
            return None

    async def _review_blocks(self, stage_key: str | None) -> str | None:
        try:
            blocked = await self.blocked(stage_key)
            if blocked is None:
                return None
            whole, ids = blocked
            if whole:
                return "Latest independent review: a blocking finding on the whole artifact."
            known = await self.current_ids(stage_key)
            # A blocking finding on the whole artifact that revising cannot fix (an incomplete
            # review, missing evidence) blocks nothing, but the briefing must not hide it.
            open_ = [
                str(f["finding_id"])
                for f in await self.review_findings(stage_key)
                if f.get("severity") == "blocking"
                and not is_fix(f)
                and not locator_item_id(str((f.get("anchor") or {}).get("locator") or ""))
            ]
        except ArtifactError:
            return None
        tail = (
            f" Open on the whole artifact, not fixable by revising: {', '.join(open_)}."
            if open_
            else ""
        )
        if not ids:
            return "Latest independent review: no blocking finding." + tail
        clean = [i for i in known if i not in ids]
        return (
            f"Latest independent review: blocking findings on {', '.join(sorted(ids))}; "
            f"without one: {', '.join(clean) or 'none'}." + tail
        )

    async def stage_reads(self, stage_key: str | None) -> list[str]:
        """What `read_artifact` returns for the latest primary artifact, review and evidence
        records of the current attempt, each under a heading that names the artifact. An
        artifact that cannot be read is named with the reason."""
        groups = [
            [r for r in self.refs.values() if r.role == "primary"],
            [
                r
                for r in self.refs.values()
                if r.role == "review" and r.schema_id.startswith("review.findings/")
            ],
            [r for r in self.refs.values() if r.schema_id.startswith("evidence.records/")],
        ]
        out: list[str] = []
        seen: set[str] = set()
        for refs in groups:
            ref = self._latest(refs, stage_key)
            if ref is None or ref.artifact_id in seen:
                continue
            seen.add(ref.artifact_id)
            try:
                body = await self.read(ref.artifact_id)
            except ArtifactError as exc:
                body = f"(could not be read: {exc})"
            out.append(f"## {ref.artifact_id}: {ref.schema_id}, role={ref.role}\n{body}")
        return out

    async def _latest_review(self, stage_key: str | None):
        latest = self._latest(
            [
                r
                for r in self.refs.values()
                if r.role == "review" and r.schema_id.startswith("review.findings/")
            ],
            stage_key,
        )
        return await self.json(latest.artifact_id) if latest else None

    def _latest(self, refs: list[ConsultArtifact], stage_key: str | None):
        """The highest version of the current attempt. Versions restart with each attempt, so an
        earlier attempt's v4 is older than this one's v2; refs without an attempt id are
        compared by version (older Platforms)."""
        refs = [r for r in refs if stage_key is None or r.stage_key in (None, stage_key)]
        if self.current_stage_run and any(r.stage_run_id for r in refs):
            refs = [r for r in refs if r.stage_run_id == self.current_stage_run]
        return max(refs, key=lambda r: r.version) if refs else None


def _keys_with_sizes(doc: dict[str, Any]) -> str:
    """Top-level keys; a list shows its length, so a cut page still tells how many items exist."""
    return ", ".join(
        f"{key} (list of {len(value)})" if isinstance(value, list) else key
        for key, value in doc.items()
    )


def _page(body: str, offset: int) -> str:
    offset = max(0, offset)
    chunk = body[offset : offset + PAGE]
    rest = len(body) - offset - len(chunk)
    tail = (
        f"\n[CUT: characters {offset + 1} to {offset + len(chunk)} of {len(body)} are shown; "
        f"{rest} characters are not shown. Read again with offset={offset + PAGE} for the rest, "
        "or use section=<key> to read one part.]"
        if rest > 0
        else ""
    )
    return chunk + tail


def _hypotheses(doc: dict[str, Any], section: str | None) -> str:
    items = [h for h in doc.get("hypotheses", []) if isinstance(h, dict)]
    if section:
        for h in items:
            if str(h.get("id")) == section:
                return json.dumps(h, indent=1, ensure_ascii=False)
        for key in ("open_tensions", "disagreements"):
            if section == key:
                return _page(json.dumps(doc.get(key), indent=1, ensure_ascii=False), 0)
        return f"No hypothesis {section!r}. Ids: {', '.join(str(h.get('id')) for h in items)}"
    lines = [f"{len(items)} hypotheses (read one with section=<id> for every field):"]
    for h in items:
        lines.append(
            f"- {h.get('id')} [risk={h.get('risk', '?')}, "
            f"evidence={len(h.get('evidence_refs') or [])} cards]: {h.get('statement', '')}"
        )
        if h.get("falsification_criteria"):
            lines.append(f"  falsified if: {h['falsification_criteria']}")
    extra = [k for k in ("open_tensions", "disagreements") if doc.get(k)]
    if extra:
        lines.append(f"Other sections (read with section=<name>): {', '.join(extra)}")
    return "\n".join(lines)


def _analysis_roles(doc: dict[str, Any]) -> str:
    """Per hypothesis, which analysis the verdict reads and which analyses of chosen findings run
    beside it, from the plan's own fields, so a covariate list of one is not read as the other's."""
    lines = []
    for h in doc.get("hypotheses") or []:
        program = h.get("program") if isinstance(h, dict) else None
        if not isinstance(program, dict) or not program:
            continue
        covs = ", ".join(program.get("covariates") or []) or "none"
        main = program.get("experiment_id") or "the main program"
        lines.append(
            f"- {h.get('id')}: the verdict reads {main} (covariates: {covs}, computed twice)"
        )
        for a in h.get("chosen_analyses") or []:
            if a.get("approach") == "code":
                lines.append(
                    f"  beside it: {a.get('analysis_id')} (the researcher's own code "
                    f"{str((a.get('method') or {}).get('code_sha256') or '')[:12]}, its covariates "
                    "are in its code, computed once, never raises the claim)"
                )
            elif a.get("differs"):
                ran = (a.get("method") or {}).get("program") or {}
                lines.append(
                    f"  beside it: {a.get('node_id')} ({ran.get('family')}, covariates: "
                    f"{', '.join(ran.get('covariates') or []) or 'none'}, differs in "
                    f"{', '.join(a['differs'])})"
                )
    if not lines:
        return ""
    return "Analyses per hypothesis (the verdict reads one; the others run beside it):\n" + (
        "\n".join(lines) + "\n"
    )


def _findings(doc: dict[str, Any]) -> str:
    lines = [f"Review round {doc.get('round')}: passed={doc.get('passed')}"]
    for f in doc.get("findings", []):
        anchor = f.get("anchor") or {}
        lines.append(
            f"- {f.get('finding_id')} [{f.get('severity')}/{f.get('category', 'other')}] "
            f"@ {anchor.get('locator')}: {f.get('issue')}"
            + (f" | suggestion: {f.get('suggestion')}" if f.get("suggestion") else "")
        )
    return "\n".join(lines)


def _records(doc: dict[str, Any], ledger: list[str], step: NextStepKind | None) -> str:
    lines = ["record_id | analysis_id | verdict | grade | p_adj"]
    for r in doc.get("records") or []:
        if isinstance(r, dict):
            lines.append(
                f"{r.get('record_id')} | {r.get('analysis_id')} | {r.get('verdict')} | "
                f"{r.get('grade')} | {r.get('p_adj')}"
            )
    lines += ledger
    lines.append(f"next step: {step.value}" if step else "next step: none computed")
    return "\n".join(lines)


def _markdown(text: str, section: str | None, offset: int) -> str:
    headings = list(_HEADING.finditer(text))
    if section:
        wanted = section.strip().lower().lstrip("#").strip()
        for i, match in enumerate(headings):
            if wanted in match.group(2).lower():
                level = len(match.group(1))
                end = len(text)
                for later in headings[i + 1 :]:
                    if len(later.group(1)) <= level:
                        end = later.start()
                        break
                return _page(text[match.start() : end], offset)
        return f"No section matching {section!r}. Sections: " + "; ".join(
            m.group(2) for m in headings
        )
    if offset == 0 and len(text) > PAGE and headings:
        toc = "\n".join(f"{m.group(1)} {m.group(2)}" for m in headings)
        return f"Sections (read one with section=<title>):\n{toc}\n\n---\n" + _page(text, 0)
    return _page(text, offset)

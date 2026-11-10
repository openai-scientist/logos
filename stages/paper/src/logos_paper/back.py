"""The back matter code writes: the declarations (with what only the authors can state marked as
awaiting them), the statement of AI use, data and code availability, and the reproducibility
record of the analysis."""

from __future__ import annotations

from collections.abc import Mapping

from logos_contract.handoff import DatasetSnapshot, EvidenceBundle

from logos_paper.document import Block
from logos_paper.facts import Fact
from logos_paper.methods import _h, _list, _p, _ref

AWAITING = "[awaiting author: {what}]"
#: What only the authors can state, by declaration heading.
AUTHOR_ONLY = {
    "Authors and affiliations": "the names, affiliations and ORCID identifiers of the authors",
    "Contributions": "the contribution of each author (CRediT roles)",
    "Funding": "the sources of funding and the role of the funders",
    "Competing interests": "the competing interests of each author",
    "Ethics": "whether an ethics committee reviewed the use of these data, or why none was needed",
}
SCRIBE_SECTIONS = (
    "the title, the abstract, the introduction, the narrative of the main results, the "
    "discussion and the conclusion"
)


def awaiting(what: str) -> str:
    return AWAITING.format(what=what)


def back_blocks(
    snapshot: DatasetSnapshot, bundle: EvidenceBundle, facts: Mapping[str, Fact]
) -> list[Block]:
    blocks = [_h("declarations", "Declarations", 1)]
    for heading, what in AUTHOR_ONLY.items():
        blocks += [_h("declarations", heading), _p("declarations", awaiting(what))]
    blocks += [_h("declarations", "Use of artificial intelligence"), _ai_use(facts)]
    blocks += [_h("declarations", "Data availability"), _data(snapshot)]
    blocks += [
        _h("declarations", "Code availability"),
        _p(
            "declarations",
            "The locked plan, every analysis program with its seed, the replication package and",
            "the editable sources of this paper are in the paper pack; the reproducibility",
            "record below gives their hashes.",
        ),
    ]
    blocks += _reproducibility(bundle, facts)
    return blocks


def _ai_use(facts: Mapping[str, Fact]) -> Block:
    models = [
        f"{role} model {_ref(facts, 'model.' + role)}"
        for role in ("stage", "review", "vision")
        if f"model.{role}" in facts
    ]
    return _p(
        "declarations",
        f"Language models drafted {SCRIBE_SECTIONS} of this paper.",
        f"In this stage they were the {_list(models)}." if models else "",
        "They wrote words only: every number is printed by code from the facts table, every",
        "citation names a record of the literature base, and code refused a sentence whose",
        "strength the verdict of its claim does not allow. Code wrote the methods, the tables,",
        "the verdict statements, the figures, the reporting checklist and these declarations",
        "from the locked plan and the evidence bundle. Earlier stages used language models to",
        "screen the literature, draft the hypotheses and the plan, and explore after the",
        "unseal; their run records name those models. The authors are responsible for the",
        "content; " + awaiting("a statement that the authors checked every model-written section"),
    )


def _data(snapshot: DatasetSnapshot) -> Block:
    parts = []
    for source in snapshot.sources:
        licence = source.get("licence") or "licence not recorded"
        where = source.get("url") or source.get("origin") or "the researchers' copy"
        parts.append(f"{source.get('filename', source.get('id', 'a source'))} ({licence}; {where})")
    return _p(
        "declarations",
        f"The analysis used {_list(parts)}.",
        "No row of the data is in the paper pack; the pack holds aggregates only.",
    )


def _reproducibility(bundle: EvidenceBundle, facts: Mapping[str, Fact]) -> list[Block]:
    items = [
        f"Plan hash {_ref(facts, 'lock.spec_hash')}; program hash "
        f"{_ref(facts, 'lock.program_hash')}; golden outputs hash "
        f"{_ref(facts, 'lock.golden_outputs_hash')}.",
        f"Split digest {_ref(facts, 'lock.split_digest')}; base seed {_ref(facts, 'seed.base')}.",
    ]
    files = [
        f"{role} file {_ref(facts, role + '.sha256')}"
        for role in ("primary", "validation")
        if f"{role}.sha256" in facts
    ]
    if files:
        items.append("File hashes: " + _list(files) + ".")
    libraries = sorted(f[len("lib.") :] for f in facts if f.startswith("lib."))
    if libraries:
        items.append(
            "Libraries: " + _list([f"{name} {_ref(facts, 'lib.' + name)}" for name in libraries])
        )
        items[-1] += "."
    replicator = bundle.replicator_report or {}
    if replicator.get("entries"):
        items.append(
            f"A second computation reran {_ref(facts, 'replicator.entries')} programs from the "
            f"locked code; {_ref(facts, 'replicator.equal')} gave the published result hash."
        )
    else:
        items.append("No second computation reran the programs.")
    return [
        _h("reproducibility", "Reproducibility record", 1),
        Block(kind="list", anchor="reproducibility", items=items),
    ]

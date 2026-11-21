"""What the terms of a dataset allow, and whether it may be copied to the Platform.

Four classes, no more. ``open`` and ``attribution`` may be redistributed. ``no_redistribution``
may not be copied to shared storage at all. ``unknown`` means nobody has read the terms, and it
behaves as a refusal until the researcher records that they did.

The two refusals are not symmetric, on purpose. Confirming an ``unknown`` licence asserts a fact
the researcher can establish by reading the terms. There is no equivalent assertion for terms that
already forbid redistribution: the researcher is not a party to them and cannot waive them on the
rights holder's behalf. So ``unknown`` is confirmable and ``no_redistribution`` is not, whatever
any confirmation says.
"""

import re

from logos_contract.connectors import LicenceClass

from logos_connectors.errors import ConnectorError

__all__ = ["classify", "refuse_unless_redistributable"]

#: Identifiers that redistribute freely, by their SPDX name.
_OPEN = frozenset(
    {
        "CC0-1.0",
        "PDDL-1.0",
        "ODC-PDDL-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "Unlicense",
    }
)
#: Identifiers that redistribute with a credit, or under the same terms.
_ATTRIBUTION = frozenset(
    {
        "CC-BY-4.0",
        "CC-BY-3.0",
        "CC-BY-SA-4.0",
        "CC-BY-SA-3.0",
        "ODbL-1.0",
        "ODC-BY-1.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-3.0-only",
        # Government open-data licences, which the CKAN portals the discovery package searches
        # publish under: each allows copying with a credit.
        "OGL-UK-3.0",
        "OGL-Canada-2.0",
        "etalab-2.0",
        "NLOD-2.0",
        "DL-DE-BY-2.0",
    }
)
#: Identifiers that forbid copying the data on, whatever else they allow. ``NC`` and ``ND`` are
#: here because a shared store serves a whole institution and derives tables from the file.
_NO_REDISTRIBUTION = frozenset(
    {
        "CC-BY-NC-4.0",
        "CC-BY-NC-3.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-NC-ND-4.0",
        "proprietary",
        "custom-dua",
    }
)
#: Spellings repositories use for the identifiers above. A name a repository invents is not
#: guessed at: it stays ``unknown`` and the researcher reads the terms.
_SPELLINGS = {
    "cc0": "CC0-1.0",
    "cc-zero": "CC0-1.0",
    "cc0 1.0": "CC0-1.0",
    "public domain": "CC0-1.0",
    "publicdomain": "CC0-1.0",
    "cc-by": "CC-BY-4.0",
    "cc by 4.0": "CC-BY-4.0",
    "creative commons attribution": "CC-BY-4.0",
    "cc-by-sa": "CC-BY-SA-4.0",
    "cc-by-nc": "CC-BY-NC-4.0",
    "cc by-nc 4.0": "CC-BY-NC-4.0",
    "cc-by-nd": "CC-BY-ND-4.0",
    "odbl": "ODbL-1.0",
    "odc-odbl": "ODbL-1.0",
    "creative commons attribution 4.0 international": "CC-BY-4.0",
    "open government licence v3.0": "OGL-UK-3.0",
    "uk-ogl": "OGL-UK-3.0",
    "nlod": "NLOD-2.0",
    "odc-by": "ODC-BY-1.0",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "mit license": "MIT",
    "all rights reserved": "proprietary",
    "restricted": "proprietary",
    "data use agreement": "custom-dua",
}
_PUNCTUATION = re.compile(r"[\s_]+")


def _spdx(licence: str) -> str:
    """The SPDX name of a licence as a repository spelled it, or the text itself when unmapped."""
    text = _PUNCTUATION.sub(" ", licence.strip().lower())
    if text in _SPELLINGS:
        return _SPELLINGS[text]
    exact = {name.lower(): name for name in _OPEN | _ATTRIBUTION | _NO_REDISTRIBUTION}
    hyphenated = text.replace(" ", "-")
    return exact.get(hyphenated, exact.get(text, licence.strip()))


_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
_VERSION = re.compile(r"v?[0-9]+(?:\.[0-9]+)*")
#: Words a licence's long name holds besides its family: "Creative Commons Attribution 4.0
#: International", "Open Government Licence - Canada". Nothing else may be left over.
_NAME_WORDS = frozenset(
    {
        "alike", "and", "attribution", "by", "canada", "cc", "cc0", "commons", "content",
        "contents", "creative", "database", "dbcl", "de", "dedication", "deed", "dl", "domain",
        "etalab", "generic", "government", "international", "licence", "licences", "license",
        "licenses", "nlod", "odbl", "of", "ogl", "open", "ouverte", "pddl", "ported", "public",
        "sa", "share", "sharealike", "the", "uk", "universal", "unported", "v", "version",
        "waiver", "zero",
    }
)  # fmt: skip
_NO_COPY_WORDS = frozenset({"nc", "nd", "noncommercial", "noderivatives", "noderivs"})


def _has(tokens: list[str], *words: str) -> bool:
    """Whether ``words`` appear one after the other."""
    n = len(words)
    return any(tuple(tokens[i : i + n]) == words for i in range(len(tokens) - n + 1))


def _family(licence: str) -> LicenceClass:
    """The class of a licence written out in full rather than by its identifier.

    Repositories write the same licence many ways ("CC BY 4.0 Attribution 4.0 International",
    "Open Government Licence - Canada"), so a family is read from its words. The text must be the
    name of one licence and nothing more: a word that belongs to no licence name ("scientific
    use", "for data", "no resale") leaves the terms ``unknown``, because terms that only mention
    a licence are not that licence, and reading them is the researcher's.
    """
    tokens = _TOKEN.findall(licence.lower())
    creative = "cc" in tokens or _has(tokens, "creative", "commons")
    # A Creative Commons clause against commerce or derivatives forbids the copy, whether or not
    # the name says "Creative Commons": "Attribution-NonCommercial 4.0 International" is one.
    if (creative or "attribution" in tokens) and (
        _NO_COPY_WORDS & set(tokens)
        or _has(tokens, "non", "commercial")
        or _has(tokens, "no", "derivatives")
    ):
        return "no_redistribution"
    left = [t for t in tokens if t not in _NAME_WORDS and not _VERSION.fullmatch(t)]
    if left:
        return "unknown"
    licence_word = bool({"licence", "license", "licences", "licenses"} & set(tokens))
    versioned = any(_VERSION.fullmatch(t) for t in tokens)
    if (
        _has(tokens, "cc", "by")
        or (creative and "attribution" in tokens)
        or ("attribution" in tokens and versioned)
        or {"odbl", "ogl", "etalab", "nlod"} & set(tokens)
        or _has(tokens, "dl", "de", "by")
        or _has(tokens, "licence", "ouverte")
        or (
            licence_word
            and (_has(tokens, "open", "government") or _has(tokens, "open", "database"))
        )
    ):
        return "attribution"
    if {"cc0", "pddl"} & set(tokens):
        return "open"
    return "unknown"


def classify(licence: str | None) -> LicenceClass:
    """Which of the four classes a licence falls in. Anything unrecognised is ``unknown``."""
    if not licence or not licence.strip():
        return "unknown"
    name = _spdx(licence)
    if name in _OPEN:
        return "open"
    if name in _ATTRIBUTION:
        return "attribution"
    if name in _NO_REDISTRIBUTION:
        return "no_redistribution"
    return _family(licence)


def refuse_unless_redistributable(licence_class: LicenceClass, *, confirmed: bool) -> None:
    """Raise unless this dataset may be copied to the Platform's shared storage.

    ``confirmed`` is the researcher's record that they read the terms and the terms allow it. It
    answers ``unknown`` only; terms that already forbid redistribution are refused whatever it
    says, and the refusal names the route that does work.
    """
    if licence_class == "no_redistribution":
        raise ConnectorError("licence_not_redistributable")
    if licence_class == "unknown" and not confirmed:
        raise ConnectorError("licence_unconfirmed")

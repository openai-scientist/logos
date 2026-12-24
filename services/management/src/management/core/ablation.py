"""The ablation ladder of the bench: one mechanism off, so the bench measures what it buys.

Two arms run the same software, model, sandbox and prompts and differ by this one setting
(``LOGOS_ABLATION``):

- ``no_critic``: no independent critic runs in any Workspace; every place that waits for one
  goes on as with no critic model, and records that no independent check ran;
- ``no_plan_check``: the design is not checked against the approved question (the critique item
  ``code:promise``), so a change of the question is neither flagged nor put to the researcher;
- ``no_skills``: the agents run without Skills: no index, no ``read_skill``, no phase Skills.

It takes effect only in bench mode (``LOGOS_BENCH_MODE=true``), which production refuses; asked
for without it, it is ignored and startup says so. Every Run records the value and a hash of
its configuration with and without it (``record``), and every research package made under it
carries its label and the check it lacked as a limitation. The other integrity rules stay on.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

NONE = "none"
NO_CRITIC = "no_critic"
NO_PLAN_CHECK = "no_plan_check"
NO_SKILLS = "no_skills"
TIERS = (NONE, NO_CRITIC, NO_PLAN_CHECK, NO_SKILLS)

#: what the package says it lacks, by tier
LIMITATIONS = {
    NO_CRITIC: "No independent check ran (ablation: no_critic, bench only).",
    NO_PLAN_CHECK: "The plan was not checked against the approved question "
    "(ablation: no_plan_check, bench only).",
    NO_SKILLS: "The agents ran without Skills (ablation: no_skills, bench only).",
}

_current = NONE


def configure(settings: Any) -> str:
    """Set the ablation of this process from ``settings`` and say it in the log: on in bench
    mode only, ignored with a warning otherwise. Returns the ablation in effect."""
    global _current
    asked = getattr(settings, "logos_ablation", NONE) or NONE
    bench = bool(getattr(settings, "logos_bench_mode", False))
    if asked != NONE and not bench:
        logger.warning(
            "LOGOS_ABLATION=%s is ignored: it takes effect only with LOGOS_BENCH_MODE=true",
            asked,
        )
        asked = NONE
    elif asked != NONE:
        logger.warning("Ablation %s is on: bench mode, every Run and package is labelled", asked)
    _current = asked
    return _current


def current() -> str:
    return _current


def is_off(tier: str) -> bool:
    """Whether the mechanism ``tier`` names is switched off in this process."""
    return _current == tier


def label() -> str | None:
    """What a Run and a package made under the ablation show; None with none."""
    return None if _current == NONE else f"ablation: {_current}, bench only"


def limitation() -> str | None:
    return LIMITATIONS.get(_current)


def marked(contents: dict[str, Any], report: str) -> tuple[dict[str, Any], str]:
    """A research package's contents and report as an arm made under the ablation shows them:
    the label heads the report, and the check it lacked is one more limitation. Unchanged with
    none."""
    if (shown := label()) is None:
        return contents, report
    lacked = limitation()
    contents = {
        **contents,
        "ablation": shown,
        "limitations": [*contents["limitations"], {"source": "ablation", "text": lacked}],
    }
    return contents, f"> **{shown}.** {lacked}\n\n{report}"


def _sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record(values: dict[str, Any], environment: dict[str, Any]) -> dict[str, Any]:
    """What a Run's opening record holds of the ablation: its value, its label, and the sha256
    of the effective configuration (the Run's values and environment) with the ablation in it
    and without it. Two arms of the bench differ only by this flag when their
    ``without_ablation_sha256`` match."""
    base = {"values": values, "environment": environment}
    return {
        "value": _current,
        "label": label(),
        "configuration_sha256": _sha256({**base, "ablation": _current}),
        "without_ablation_sha256": _sha256(base),
    }

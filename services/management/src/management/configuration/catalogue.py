"""Every setting of the Workspaces, declared once: its type, its default, the scopes that may set
it and when a change takes effect. Nothing else names a default: the runtime reads only values
resolved from here (``resolve``), and an unknown key is an error, never a silent default.

The titles and help are the catalogue's own English; a screen shows them in the reader's language.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from logos_agent.config import EFFORTS
from logos_data.params import SETTABLE, Params, ParamsRefused, checked_value
from pydantic import AfterValidator, Field, TypeAdapter, ValidationError

PLATFORM, PROJECT, WORKSPACE = "platform", "project", "workspace"
#: From the widest to the nearest: the nearest scope that sets a value wins.
SCOPES = (PLATFORM, PROJECT, WORKSPACE)

#: ``run``: the value is frozen when a Run opens, and that Run keeps it to its end. ``design``: it
#: is copied into a design when the design is made, and its Protocol keeps it through the lock.
#: ``now``: it holds from the next step that reads it.
Applies = Literal["run", "design", "now"]
#: What the researcher means by a setting; None: an advanced one.
Intent = Literal["breadth", "depth", "autonomy", "evidence", "explanation"]


def _distinct(values: list[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


Mode = Literal["guided", "together", "auto"]
Explanation = Literal["brief", "standard", "teaching"]
Source = Literal["openalex", "crossref", "arxiv", "semantic_scholar"]
Sources = Annotated[list[Source], Field(min_length=1), AfterValidator(_distinct)]
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
assert set(Effort.__args__) == set(EFFORTS)  # type: ignore[attr-defined]
ModelName = Annotated[str, Field(min_length=1, max_length=200)]
ModelNames = Annotated[list[ModelName], AfterValidator(_distinct)]
Count = Annotated[int, Field(strict=True, ge=1, le=1000)]
Level = Annotated[float, Field(gt=0, le=0.2)]
Minutes = Annotated[int, Field(strict=True, ge=10, le=24 * 60)]


@dataclass(frozen=True)
class Setting:
    key: str
    type: Any
    default: Any
    applies: Applies
    title: str
    help: str
    scopes: tuple[str, ...] = SCOPES
    intent: Intent | None = None
    #: The kinds of Workspace it means something in; None: every kind.
    kinds: tuple[str, ...] | None = None
    #: For a model: the setting that lists what may be chosen beside the Platform's own model.
    choices: str | None = None

    def read(self, value: Any) -> Any:
        """``value`` as this setting holds it; ``ValidationError`` when it is none."""
        return TypeAdapter(self.type).validate_python(value)

    def schema(self) -> dict[str, Any]:
        return TypeAdapter(self.type).json_schema()

    def means_something_in(self, kind: str | None) -> bool:
        return self.kinds is None or kind is None or kind in self.kinds


_HERE = (PROJECT, WORKSPACE)

CATALOGUE: Mapping[str, Setting] = {
    s.key: s
    for s in (
        Setting(
            "question.directions", Count | None, None, "run",
            "Directions to open",
            "How many different kinds of question you expect the study to open before it settles "
            "on one. It is an expectation, not a limit: the agent may open more, or fewer with "
            "its reason. Empty: the agent decides.",
            intent="breadth", kinds=("question",),
        ),
        Setting(
            "question.full_texts", Count | None, None, "run",
            "Kept studies to read in full",
            "How many kept studies you expect the agent to read beyond the abstract. Empty: the "
            "agent decides.",
            intent="depth", kinds=("question",),
        ),
        Setting(
            "question.counterevidence", Count | None, None, "run",
            "Searches for contrary evidence",
            "How many searches you expect for null, mixed or opposing results. Empty: the agent "
            "decides.",
            intent="evidence", kinds=("question",),
        ),
        Setting(
            "agent.mode", Mode, "together", "now",
            "How far the agent goes by itself",
            "The mode a new session starts in. It never replaces an approval: what needs your "
            "decision needs it in every mode.",
            intent="autonomy",
        ),
        Setting(
            "cleaning.auto_assumption", bool, False, "run",
            "Agent applies value changes on an assumption in auto mode",
            "In auto mode, the agent may apply a change of values that cites no evidence. The "
            "change keeps an assumption-based limitation in the handoff. Off: it waits for you.",
            intent="autonomy", kinds=("data",),
        ),
        Setting(
            "cleaning.confirm_destructive", bool, True, "run",
            "Dropping or merging rows waits for you",
            "On: a step that drops or merges rows waits for your approval in every mode. Off: in "
            "auto mode the agent may approve it, and it is recorded with its impact.",
            intent="autonomy", kinds=("data",),
        ),
        Setting(
            "agent.explanation", Explanation, "standard", "now",
            "How much the agent explains",
            "brief: the result and what it rests on. standard: short reasons beside each step. "
            "teaching: the idea behind each step, at your pace.",
            scopes=_HERE, intent="explanation",
        ),
        Setting(
            "literature.sources", Sources,
            ["openalex", "crossref", "arxiv", "semantic_scholar"], "run",
            "Literature sources",
            "The open sources the agent and its reviewer search. Any other is not asked.",
            kinds=("question",),
        ),
        Setting(
            "literature.recent_years", Count | None, None, "run",
            "Only papers of the last years",
            "Searches return papers of at most this many years before the Run opened. A paper "
            "named by its DOI or by a citation is read whatever its year. Empty: any year.",
            kinds=("question",),
        ),
        Setting(
            "design.alpha", Level | None, None, "design",
            "Level of each test",
            "The chance of a false positive each primary test is held to, before a family of "
            "hypotheses shares it out. It is copied into a design when the design is made, and a "
            "locked plan keeps its own. Empty: the design standard's level.",
            kinds=("design",),
        ),
        Setting(
            "execution.run_minutes_limit", Minutes, 240, "now",
            "Longest run in the sandbox",
            "A run of a locked plan that works longer is stopped, so a run that hangs does not "
            "hold the sandbox. It is not the time a design is estimated to need.",
            scopes=(PLATFORM,), kinds=("execution",),
        ),
        Setting(
            "agent.allowed_models", ModelNames, [], "now",
            "Models offered for the agent",
            "The models of the stage endpoint a project or a Workspace may choose beside the "
            "Platform's own.",
            scopes=(PLATFORM,),
        ),
        Setting(
            "agent.model", ModelName | None, None, "run",
            "The agent's model",
            "Empty: the Platform's stage model.",
            scopes=_HERE, choices="agent.allowed_models",
        ),
        Setting(
            "agent.effort", Effort | None, None, "run",
            "How hard the agent thinks",
            "Empty: the effort of the Platform's stage model.",
            scopes=_HERE,
        ),
        Setting(
            "critic.allowed_models", ModelNames, [], "now",
            "Models offered for the reviewer",
            "The models of the review endpoint a project or a Workspace may choose beside the "
            "Platform's own.",
            scopes=(PLATFORM,),
        ),
        Setting(
            "critic.model", ModelName | None, None, "run",
            "The reviewer's model",
            "It must differ from the agent's, or the review is not independent. Empty: the "
            "Platform's review model.",
            scopes=_HERE, choices="critic.allowed_models",
        ),
        Setting(
            "critic.effort", Effort | None, None, "run",
            "How hard the reviewer thinks",
            "Empty: the effort of the Platform's review model.",
            scopes=_HERE,
        ),
    )
}  # fmt: skip


def _threshold(field: str) -> Setting:
    """A threshold of the data check suite as a default a Platform or a project gives its data
    Workspaces: its type and default are the suite's own (``logos_data.params.Params``). A
    Workspace changes it in its record, with a reason, never here."""
    info = Params.model_fields[field]

    def held(value: Any) -> Any:
        try:
            return checked_value(field, value)
        except ParamsRefused as error:
            raise ValueError(str(error)) from error

    return Setting(
        f"data.{field}", Annotated[info.annotation, AfterValidator(held)], info.default, "run",
        field.replace("_", " ").capitalize(),
        "A threshold of the data checks, as every data Workspace starts with it. A Workspace "
        "changes it with a reason, and what its old value made is marked stale.",
        scopes=(PLATFORM, PROJECT), kinds=("data",),
    )  # fmt: skip


CATALOGUE = {**CATALOGUE, **{f"data.{f}": _threshold(f) for f in SETTABLE}}

#: The settings that say how much work the researcher expects; what a Run did is counted against
#: them, and they never stop it.
EXPECTATIONS = tuple(
    k for k, s in CATALOGUE.items() if s.intent in ("breadth", "depth", "evidence")
)


class Refused(ValueError):
    """A value the catalogue does not take, with the setting it was given for."""

    def __init__(self, key: str, why: str) -> None:
        super().__init__(why)
        self.key = key
        self.why = why


def checked(scope: str, key: str, value: Any) -> Any:
    """``value`` as ``key`` holds it at ``scope``, or ``Refused`` with why."""
    setting = CATALOGUE.get(key)
    if setting is None:
        raise Refused(key, "there is no such setting")
    if scope not in setting.scopes:
        raise Refused(key, f"this setting is set at: {', '.join(setting.scopes)}")
    try:
        return setting.read(value)
    except ValidationError as error:
        raise Refused(key, error.errors()[0]["msg"]) from error

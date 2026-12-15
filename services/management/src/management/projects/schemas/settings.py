"""Project settings sections: what the Platform applies, and nothing else.

Keys are the snake_case form of the web app's form keys and values keep its own strings. How an
agent works is not here: it is in the catalogue of `management.configuration`.
`notifications` is a Platform section with no web app form yet.
"""

from datetime import datetime
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from logos_contract.language import DEFAULT_LANGUAGE, Language
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

FileType = Literal["CSV", "Excel", "SPSS", "Stata", "Parquet", "JSON"]


def _unique(values: list[Any]) -> list[Any]:
    """Drop repeats, keeping the first one, as the web app's tag inputs do."""
    return list(dict.fromkeys(values))


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeneralSettings(_Section):
    timezone: str = Field(default="Asia/Ho_Chi_Minh", max_length=64)
    #: The language the researcher reads; every engine of a run speaks it (``logos_contract``).
    language: Language = DEFAULT_LANGUAGE

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Choose a valid time zone") from exc
        return value


def _domain(value: str) -> str:
    domain = value.strip().lower()
    if not domain or "@" in domain or " " in domain or "." not in domain:
        raise ValueError("Enter a domain such as example.com, without @")
    return domain


class AccessSettings(_Section):
    inviters: Literal["managers", "researchers"] = "managers"
    default_role: Literal["researcher", "reviewer"] = "researcher"
    expiry_days: Literal["3", "7", "14", "30"] = "7"
    domains: Annotated[
        list[Annotated[str, AfterValidator(_domain)]], Field(max_length=50), AfterValidator(_unique)
    ] = []
    reviewers_see_data: bool = False


class RunsSettings(_Section):
    token_budget: int = Field(30_000_000, strict=True, gt=0, le=60_000_000)
    # the run budget is the ceiling of a run; a stage time limit is the researcher's own choice
    stage_limit: Literal["30", "60", "120", "none"] = "none"


class ReviewSettings(_Section):
    #: A plan is locked only after an independent review: of the run in a research pipeline, by
    #: the critique on another model in a Design Workspace.
    before_lock: bool = False


class DataSettings(_Section):
    same_name: Literal["version", "copy"] = "version"
    # `manager`: what a member who is not a Project Manager adds waits for a manager's approval
    # before a run may use it. A project that never saved this setting uses `none`.
    approval: Literal["none", "manager"] = "none"
    # Every file type the Platform reads, so a project that never saved this keeps accepting them.
    types: Annotated[list[FileType], Field(min_length=1), AfterValidator(_unique)] = [
        "CSV",
        "Excel",
        "SPSS",
        "Stata",
    ]
    pii: bool = True
    mask: bool = True


class SpendingSettings(_Section):
    capped: bool = True
    # Tokens all of the project's runs may use in one month (input and output).
    token_limit: int = Field(120_000_000, strict=True, gt=0, le=1_000_000_000)
    warn_at: Literal["50", "75", "80", "90"] = "80"
    at_limit: Literal["stop", "pause", "notify"] = "stop"


class NotificationSettings(_Section):
    """Project Manager's email switch per notice group, for every member of the project.

    Keys match the notice groups of members' preferences. All off until turned on; only
    notices raised while a group is on are emailed. In-app notices are unaffected.
    """

    review: bool = False
    finished: bool = False
    comments: bool = False
    members: bool = False
    budget: bool = False
    integrations: bool = False


SECTIONS: dict[str, type[_Section]] = {
    "general": GeneralSettings,
    "access": AccessSettings,
    "runs": RunsSettings,
    "review": ReviewSettings,
    "data": DataSettings,
    "spending": SpendingSettings,
    "notifications": NotificationSettings,
}

SettingsSection = Literal[
    "general",
    "access",
    "runs",
    "review",
    "data",
    "spending",
    "notifications",
]


class Capability(BaseModel):
    supported: bool = Field(description="The Platform applies this setting.")
    reason_code: str | None = None


class ProjectSettingsData(BaseModel):
    version: int = Field(description="Send it back on PATCH; 0 until the first save.")
    updated_at: datetime | None
    updated_by_user_id: str | None
    sections: dict[SettingsSection, dict[str, Any]]
    capabilities: dict[str, Capability] = Field(
        description="Keyed `<section>.<field>`; every stored field is listed."
    )


class ProjectSettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=0, description="The version the client read.")
    values: dict[str, Any] = Field(
        description="Fields of this section to change; arrays replace the stored list."
    )


class AccessPermissions(BaseModel):
    can_invite: bool = Field(description="May invite people; follows `access.inviters`.")
    can_view_invite_candidates: bool = Field(description="Same as `can_invite`.")
    can_manage_members: bool = Field(
        description="May change roles, remove members, resend or cancel invitations."
    )
    can_manage_settings: bool
    can_read_raw_datasets: bool = Field(
        description="May list, preview and download datasets; follows `reviewers_see_data`."
    )


class InvitationDefaults(BaseModel):
    default_role: Literal["researcher", "reviewer"] = Field(
        description="Preselect it in the invite dialog; any allowed role may still be sent."
    )
    allowed_roles: list[Literal["project_manager", "researcher", "reviewer"]]
    allowed_domains: list[str] = Field(description="Empty means any domain.")
    configured_expiry_days: Literal["3", "7", "14", "30"]
    effective_ttl_hours: int = Field(
        description="What an invitation sent now lasts: the setting, capped by the Platform."
    )


class AccessContext(BaseModel):
    settings_version: int
    permissions: AccessPermissions
    invitation: InvitationDefaults | None = Field(description="Null when the caller cannot invite.")

"""The wording of the emails the Platform sends. Each function returns ``(subject, text, html)``.

Every message has the same parts in the same order: a greeting, what happened, the facts
as labelled lines, what to do next, and why the person received it. The plain-text and
HTML bodies are built from the same parts, so they never say different things.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from html import escape

PRODUCT = "BeyondAI Scientist"

# Vietnam has no daylight saving time, so a fixed offset is exact.
VIETNAM_TIME = timezone(timedelta(hours=7))


def local_time(moment: datetime) -> str:
    """A moment as the readers of these emails see it on their clock."""
    if moment.tzinfo is None:
        # SQLite returns naive datetimes.
        moment = moment.replace(tzinfo=UTC)
    return f"{moment.astimezone(VIETNAM_TIME):%d %b %Y, %H:%M} (Vietnam time, GMT+7)"


ROLE_NAMES = {
    "project_manager": "Project Manager",
    "researcher": "Researcher",
    "reviewer": "Reviewer",
}


@dataclass
class _Message:
    greeting_name: str
    intro: str
    # Labelled facts, shown one per line.
    details: list[tuple[str, str]]
    # What the reader does next, in order.
    steps: list[str]
    reason: str
    notes: list[str] = field(default_factory=list)


def _render(message: _Message) -> tuple[str, str]:
    footer = [message.reason, "This is an automated message. Please do not reply to it."]

    lines = [f"Hello {message.greeting_name},", "", message.intro, ""]
    lines += [f"{label}: {value}" for label, value in message.details]
    lines += ["", "What to do next:"]
    lines += [f"{number}. {step}" for number, step in enumerate(message.steps, start=1)]
    for note in message.notes:
        lines += ["", note]
    lines += ["", "--", *footer, PRODUCT]
    text = "\n".join(lines) + "\n"

    def row(label: str, value: str) -> str:
        shown = escape(value)
        if value.startswith(("http://", "https://")):
            shown = f'<a href="{escape(value, quote=True)}">{shown}</a>'
        return (
            f'<tr><td style="padding:4px 16px 4px 0;color:#555">{escape(label)}</td>'
            f'<td style="padding:4px 0"><strong>{shown}</strong></td></tr>'
        )

    html = (
        '<div style="font-family:Arial,Helvetica,sans-serif;font-size:15px;line-height:1.5;'
        'color:#111;max-width:560px">'
        f"<p>Hello {escape(message.greeting_name)},</p>"
        f"<p>{escape(message.intro)}</p>"
        f'<table style="border-collapse:collapse">'
        f"{''.join(row(label, value) for label, value in message.details)}</table>"
        "<p><strong>What to do next</strong></p>"
        f"<ol>{''.join(f'<li>{escape(step)}</li>' for step in message.steps)}</ol>"
        f"{''.join(f'<p>{escape(note)}</p>' for note in message.notes)}"
        '<hr style="border:none;border-top:1px solid #ddd">'
        f'<p style="font-size:13px;color:#555">{"<br>".join(escape(line) for line in footer)}'
        f"<br>{PRODUCT}</p>"
        "</div>"
    )
    return text, html


def _sign_in_step(app_url: str | None, how: str = "") -> str:
    return f"Open {app_url or f'{PRODUCT}'} and sign in{how}."


def account_invite(email: str, display_name: str, app_url: str | None) -> tuple[str, str, str]:
    details = [("Email", email)]
    if app_url:
        details.append(("Sign-in page", app_url))
    text, html = _render(
        _Message(
            greeting_name=display_name,
            intro=f"An administrator created an account for you on {PRODUCT}.",
            details=details,
            steps=[
                _sign_in_step(app_url, " with this email"),
                "Enter the 6-digit code we email you, or open the sign-in link in that email.",
            ],
            reason=(
                f"You received this email because an account was created for {email}. "
                "If you did not expect it, you can ignore it."
            ),
        )
    )
    return f"Your {PRODUCT} account: sign-in details", text, html


def _duration(hours: int) -> str:
    """Whole days when the length is a number of days, otherwise hours."""
    if hours >= 24 and hours % 24 == 0:
        days = hours // 24
        return f"{days} day" if days == 1 else f"{days} days"
    return f"{hours} hour" if hours == 1 else f"{hours} hours"


def project_invite(
    *,
    recipient_name: str,
    role: str,
    expires_at: datetime,
    expires_hours: int,
    app_url: str | None,
    first_sign_in: bool = False,
) -> tuple[str, str, str]:
    """An email names no project and no person: it says what to do and links to the app.

    The project and the inviter are shown after sign-in, where access is checked.
    ``first_sign_in``: this address never signed in, so the email also says how.
    """
    role_name = ROLE_NAMES.get(role, role)
    details = [
        ("Your role", role_name),
        ("Valid until", f"{local_time(expires_at)}, in {_duration(expires_hours)}"),
    ]
    if app_url:
        details.append(("Sign-in page", app_url))
    text, html = _render(
        _Message(
            greeting_name=recipient_name,
            intro=f"You were invited to a project on {PRODUCT}.",
            details=details,
            steps=[
                *(
                    [
                        _sign_in_step(app_url, " with this email address"),
                        "Enter the 6-digit code we email you, or open the sign-in link in that "
                        "email. You need no password.",
                    ]
                    if first_sign_in
                    else [_sign_in_step(app_url)]
                ),
                "Open your invitations and choose Accept or Decline.",
            ],
            notes=[
                "You have no access to the project until you accept. After the time above "
                "the invitation can no longer be accepted, and the project manager has to "
                "send it again."
            ],
            reason=(
                "You received this email because a project manager invited "
                + ("this address. " if first_sign_in else "your account. ")
                + "If you do not want to join, decline the invitation or ignore this email."
            ),
        )
    )
    return f"Invitation to a project on {PRODUCT}", text, html


# Project notice emails: (subject, what happened, what to do next) per notice kind.
# An email leaves the platform, so it names no project, run, case or person: only the kind of
# work and a link. The app shows the rest after sign-in, where access is checked again.
_NOTICES = {
    "run_awaiting_review": (
        "Your run waits for you",
        "A research run you started stopped and waits for you: it asks a question or broke off.",
        "Open the run to answer it or to go on.",
    ),
    "run_finished": (
        "Run ended",
        "A research run in one of your projects has ended. It finished, failed or was stopped.",
        "Open the run to see how it ended and its results.",
    ),
    "run_commented": (
        "New comment",
        "A project member commented on a research report.",
        "Open the report to read the comment and reply.",
    ),
    "added_to_project": (
        "Added to project",
        "You were added to a project.",
        "Open the project to start working in it.",
    ),
    "invite_accepted": (
        "Invitation accepted",
        "Someone accepted your invitation and joined the project.",
        "Open the project's members to check their role.",
    ),
    "invite_declined": (
        "Invitation declined",
        "Someone declined your invitation to the project.",
        "Open the project's members if you want to invite someone else.",
    ),
    "member_role_changed": (
        "Role changed",
        "Your role in a project was changed.",
        "Open the project to see your new role.",
    ),
    "budget_warning": (
        "Budget warning",
        "One of your projects has used most of its model budget for this month.",
        "Open Settings, Spending to check the usage or raise the limit.",
    ),
    "budget_exceeded": (
        "Budget reached",
        "One of your projects has reached its model budget for this month.",
        "Open Settings, Spending to raise the limit if runs must continue.",
    ),
    "tokens_requested": (
        "More tokens requested",
        "A project member asks for a higher monthly token limit in one of your projects.",
        "Open Needs you in the project to raise the limit or turn the request down.",
    ),
    "tokens_decided": (
        "Token request answered",
        "A project manager answered your request for a higher monthly token limit.",
        "Open the project to read the answer.",
    ),
    "studies_added": (
        "Studies added",
        "Studies were added to one of your projects.",
        "Open Plan & usage in the project to see how many it has left.",
    ),
    "studies_low": (
        "Few studies left",
        "One of your projects has one study left, or none.",
        "Open Plan & usage in the project to add studies.",
    ),
    "plan_ending": (
        "Plan ends soon",
        "The plan of one of your projects ends within three days and has studies unused.",
        "Open Plan & usage in the project to add a month, which keeps them.",
    ),
    "study_finished": (
        "Study finished",
        "A study in one of your projects was run to its conclusion.",
        "Open the project's research report to read the result.",
    ),
    "design_assigned": (
        "Question to design",
        "A project manager gave you a question to design an experiment for.",
        "Open Needs you in the project to see the question and its designs.",
    ),
    "link_requested": (
        "Link to review",
        "A project member asks to pass a result of one workspace on to another.",
        "Open the project's link requests to approve it, ask for changes or reject it.",
    ),
    "link_decided": (
        "Link decided",
        "A project manager decided on your request to pass a result on to another workspace.",
        "Open the request to read the decision and, if it was approved, accept or decline it.",
    ),
    "link_answered": (
        "Link answered",
        "A member accepted or declined a link you asked for or decided on.",
        "Open the project's link requests to see what runs now.",
    ),
    "workspace_assigned": (
        "Workspace assigned to you",
        "A project manager gave you a workspace, and the dataset it studies, to run.",
        "Open the workspace to see the dataset and when the work is due.",
    ),
    "design_submitted": (
        "Design to review",
        "A project member submitted an experiment design for approval.",
        "Open Needs you in the project to approve the design or return it.",
    ),
    "design_decided": (
        "Design decided",
        "A project manager approved or returned the design you submitted.",
        "Open the project's designs to read the decision.",
    ),
    "integration_failed": (
        "Integration failed",
        "A connected chat channel of one of your projects can no longer receive updates.",
        "Open the project's integrations and reconnect the channel.",
    ),
}


def notice_kinds() -> frozenset[str]:
    """The notice kinds that have an email."""
    return frozenset(_NOTICES)


def project_notice(
    kind: str,
    *,
    recipient_name: str,
    project_url: str | None,
) -> tuple[str, str, str]:
    title, intro, step = _NOTICES[kind]
    details = [("Link", project_url)] if project_url else []
    text, html = _render(
        _Message(
            greeting_name=recipient_name,
            intro=intro,
            details=details,
            steps=[_sign_in_step(project_url), step],
            reason=(
                "You received this email because email notices are on for one of your "
                "projects. A Project Manager can turn them off in the project's settings."
            ),
        )
    )
    return title, text, html

"""The Critic: an independent review of a completed stage, with a guarded report."""

from logos_contract import ConsultationRequest, CriticReport

from logos_oversight.agent import run_consultation_agent
from logos_oversight.llm import ChatLLM
from logos_oversight.tools import Session, critic_finish, critic_tools, report_summary

CRITIC_MAX_STEPS = 12


async def run_critic(
    req: ConsultationRequest,
    session: Session,
    llm: ChatLLM,
    *,
    system: str,
    start: str,
    token_cap: int,
) -> CriticReport:
    """Raises AgentLimit or LLMError; the caller turns them into a failed consultation."""
    report: CriticReport = await run_consultation_agent(
        llm,
        system=system,
        user=start,
        tools=critic_tools(session),
        finish=critic_finish(session),
        finish_name="report",
        finish_summary=report_summary,
        actor="critic",
        trace=session.trace,
        meter=session.meter,
        max_steps=CRITIC_MAX_STEPS,
        token_cap=token_cap,
    )
    lead, critic = req.models.lead, req.models.critic
    report.model = f"{critic.provider}/{critic.model}"
    if (critic.provider, critic.model) == (lead.provider, lead.model):
        report.model_shared_with = "lead"
    return report

"""The critic runs on its own model, read from its own setting."""

from __future__ import annotations

from logos_agent import (
    AgentConfig,
)


def test_the_critic_model_is_read_from_its_own_setting():
    env = {
        "LOGOS_AGENT_BASE_URL": "http://router.local/v1",
        "LOGOS_AGENT_API_KEY": "k",
        "LOGOS_AGENT_MODEL": "assistant-m",
    }
    assert AgentConfig.from_env(env).critic() is None
    config = AgentConfig.from_env({**env, "LOGOS_AGENT_CRITIC_MODEL": "critic-m"})
    critic = config.critic()
    assert critic is not None and critic.model == "critic-m"
    assert critic.base_url == config.base_url and critic.critic_model is None

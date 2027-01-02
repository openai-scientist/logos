"""Keep secret values out of logs and failure messages: the code lives in ``logos_agent.redact``."""

from logos_agent.redact import install_log_scrubbing, register, scrub

__all__ = ["install_log_scrubbing", "register", "scrub"]

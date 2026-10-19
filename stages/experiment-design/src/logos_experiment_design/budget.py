"""The run's LLM token budget: the engine owns the count (``ctx.usage``) and the cap."""

from logos_engine import UsageMeter

DEFAULT_CAP = 1_000_000


class Budget:
    """Read the engine's token total against its cap; charge tokens the provider did not report.

    Known provider usage reaches ``usage`` through the client; ``charge`` adds only what the
    science must assume (a ceiling or the request's ``max_tokens``) and the judge's tokens.
    """

    def __init__(self, cap: int = DEFAULT_CAP, usage: UsageMeter | None = None):
        self.cap = cap
        self.usage = usage or UsageMeter()

    @property
    def used(self) -> int:
        return self.usage.total

    @property
    def left(self) -> int:
        return self.cap - self.used

    @property
    def exhausted(self) -> bool:
        return self.used >= self.cap

    @property
    def over(self) -> bool:
        return self.used > self.cap

    def charge(self, tokens: int, role: str = "stage") -> None:
        self.usage.add(role, tokens, 0)

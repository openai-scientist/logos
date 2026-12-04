"""One token budget tree: run -> stage -> task/agent.

Tokens are the fresh input plus the output: input the provider served from its cache is not
charged here (``Usage`` keeps it apart), and tokens the provider did not report are not charged
at all (``Usage.assumed`` counts them). A budget never refuses a call by itself:
``charge`` only counts. The caller checks ``exhausted`` before it starts the next call, so a call
that starts with one token left still runs and the next one sees the exhausted budget.
"""

from __future__ import annotations

import threading
from typing import Literal

Binding = Literal["run", "stage"]


class BudgetExhausted(RuntimeError):
    """The run's token budget is used up (the run limit binds): the run pauses ``budget``."""


class StageCapReached(RuntimeError):
    """The stage's own token cap is used up (the stage limit binds): the stage ends incomplete."""


class TokenBudget:
    """A token limit with an optional parent. ``charge`` adds to this budget and every ancestor."""

    def __init__(
        self,
        limit: int,
        *,
        name: str,
        parent: TokenBudget | None = None,
        used: int = 0,
        binding: Binding = "stage",
    ):
        if limit < 0:
            raise ValueError("a token budget limit cannot be negative")
        self.name = name
        self.parent = parent
        self._used = max(0, used)
        # Tokens the child spent before a resume are already counted in the ancestors, so they
        # are part of the room the parent has now.
        self.limit = limit if parent is None else min(limit, self._used + parent.remaining)
        self._binding = binding
        self._closed = False
        self._lock = threading.Lock()

    @classmethod
    def stage_root(
        cls, stage_max_tokens: int, run_tokens: int, *, name: str = "stage"
    ) -> TokenBudget:
        """The root of a stage run: the smaller of the stage cap and the tokens the run has left.
        ``binding`` says which one that is (a tie goes to the run). A stage cap of 0 sets none:
        the run's tokens are the only ceiling, and the run pauses when they are used up."""
        if stage_max_tokens <= 0 or run_tokens <= stage_max_tokens:
            return cls(run_tokens, name=name, binding="run")
        return cls(stage_max_tokens, name=name, binding="stage")

    @property
    def binding(self) -> Binding:
        """Which limit is the smaller one; a child answers for its root."""
        return self._binding if self.parent is None else self.parent.binding

    def close(self) -> None:
        """End this budget now: it is exhausted, the stage limit binds, and ``ensure_open`` raises
        ``StageCapReached`` here and in every child. Only a root can be closed."""
        if self.parent is not None:
            raise ValueError("only the root of a budget tree can be closed")
        self._binding = "stage"
        self._closed = True

    @property
    def closed(self) -> bool:
        """True when the root was closed (the stage was asked to end)."""
        return self._closed if self.parent is None else self.parent.closed

    def child(self, name: str, cap: int, *, used: int = 0) -> TokenBudget:
        """A sub-budget limited by ``cap`` and by what this budget has left now. ``used`` are
        tokens the child spent before a resume: they count for the child only, because the
        ancestors already hold them (the stage's persisted usage)."""
        return TokenBudget(cap, name=name, parent=self, used=used)

    def charge(self, tokens: int, *, ancestors: bool = True) -> None:
        """Count ``tokens`` here and in every ancestor; ``ancestors=False`` counts them here
        only (the spend of work another budget of the tree already holds)."""
        amount = max(0, int(tokens))
        node: TokenBudget | None = self
        while node is not None:
            with node._lock:
                node._used += amount
            node = node.parent if ancestors else None

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def _room(self) -> int:
        if self.closed:
            return 0
        room = self.limit - self.used
        return room if self.parent is None else min(room, self.parent._room())

    @property
    def remaining(self) -> int:
        """Tokens left here and in every ancestor, never below zero."""
        return max(0, self._room())

    @property
    def exhausted(self) -> bool:
        return self._room() <= 0

    @property
    def over(self) -> bool:
        """True when more than the limit was spent (the last call went past it)."""
        return self._room() < 0

    def ensure_open(self) -> None:
        """Raise the error for the binding limit when this budget is exhausted."""
        if self.exhausted:
            if self.closed:
                raise StageCapReached(f"the stage was asked to end ({self.name})")
            if self.binding == "run":
                raise BudgetExhausted(f"the run token budget is used up ({self.name})")
            raise StageCapReached(f"the stage token cap is used up ({self.name})")

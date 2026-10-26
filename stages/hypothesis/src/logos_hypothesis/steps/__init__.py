"""The ten steps of the engine, in order. Each module has ``async def run(ctx, kit)``."""

UNDERSTAND = "understand"
SEARCH = "search"
SCREEN = "screen"
EXTRACT = "extract"
SYNTHESIZE = "synthesize"
EXPLORE = "explore"
HYPOTHESIZE = "hypothesize"
CRITIQUE = "critique"
VERIFY = "verify"
LOCK = "lock"

ORDER = (
    UNDERSTAND,
    SEARCH,
    SCREEN,
    EXTRACT,
    SYNTHESIZE,
    EXPLORE,
    HYPOTHESIZE,
    CRITIQUE,
    VERIFY,
    LOCK,
)


def upstream(step_key: str) -> tuple[str, ...]:
    """The steps before ``step_key``: the files of these are what it works from."""
    return ORDER[: ORDER.index(step_key)]

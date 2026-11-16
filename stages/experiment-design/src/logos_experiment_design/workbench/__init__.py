"""The workbench mode of the stage: code builds a valid design and a first answer at once, the agent
explains the design and may change the family of a hypothesis, and the researcher locks it.

``state`` is the only module the tools import; it has no other import from the stage, so the
tools and this package do not form a cycle. The other modules build the design (``build``), pick
the family (``families``), check the design (``check``) and word the prompt (``prompt``)."""

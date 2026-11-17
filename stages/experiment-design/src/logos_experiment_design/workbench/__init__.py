"""The workbench mode of the stage: code builds a valid design and a first answer at once, the agent
explains it and changes any part of it it has a reason to change, each change a choice code keeps
and applies on every rebuild, and the researcher locks it.

``state`` is the module the tools import; its one import from the stage is made inside
``gaps_of`` (the predicates of ``choices``), so the tools and this package do not form a cycle.
The other modules build the design (``build``), keep and apply the agent's choices (``choices``),
pick the family (``families``) and word the prompt (``prompt``)."""

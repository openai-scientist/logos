"""The chain of the four Workspaces: Data, Question, Design and Execution, each run several times on
the same package from the stage before it, its last package handed to the next.

``task chain -- run`` drives it through the public API; ``task chain -- report`` writes one HTML
page from the raw folder, in the order a reader needs it: stability first, then the integrity of the
chain, the limitations carried, the bottlenecks, and what the research is worth."""

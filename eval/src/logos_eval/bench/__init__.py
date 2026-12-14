"""One bench for every Workspace: one contract, one runner, one set of rules, one report.

A suite (``contract.Suite``) names its cases, runs one through the platform's public API, turns
what came back into a package and scores it. ``runner`` runs any suite, ``gates`` holds the eight
violations nothing makes up for, ``verdict`` decides on situations, ``freeze`` registers a held-out
run before it starts and ``report`` writes what is published. The shared scorer is ``trust``, which
never imports this package."""

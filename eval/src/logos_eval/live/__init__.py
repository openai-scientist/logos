"""The data Workspace on a running stack: real agent, real model, sandbox without network.

``task live:data -- <scenario>`` runs it, by hand and in no test tier. It drives the platform
through its public API with the S1 client, prints one line per milestone as it happens and ends
each scenario with a table of what must be seen, what was seen and whether it passed."""

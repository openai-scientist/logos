"""The Writing Bank inside the writing stage (logos spec 11, option B).

The stage never calls the bank: a run receives a snapshot of one bank release, and these modules
recompute, from that snapshot, the answers the bank's own code gives (the allowed strength of a
claim, the rules and frames of a step, the convergence checks of a plan). A parity test holds them
to the cases the bank exports for the same release and commit.
"""

"""The bridge from the Data Workspace of LOGOS to the trust bench.

``drive`` runs the Workspace through the public API and keeps what the platform returned,
``project`` turns that record into one ``bench.claims/v1`` package with no network, ``keys`` turns
the frozen S1 keys into ``bench.truth/v1``. Nothing of ``trust`` imports this package."""

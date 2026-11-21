"""What every reader of outside data shares, so that two readers cannot answer differently.

- ``errors``: the stable refusal reasons and the fixed text a researcher may see for each.
- ``types``: a column, a table and a stream of rows, as every connection kind hands them back.
- ``checksum``: the digests of a download taken while it streams, held to what the source
  published.
- ``licence``: the four classes of terms, and the one rule for what may reach shared storage.
- ``files``: a file's format from its name and the digests a repository publishes for it.

The Platform's connections, its public import and the discovery package read through these, and
the dataset engine classifies a licence with the same function the Platform's import gate uses.
Searching a repository stays in ``logos_discovery``; reading a connection stays in the Platform,
which owns its credentials.
"""

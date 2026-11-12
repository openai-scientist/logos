"""The connector core: one interface every data source implements.

A source answers three verbs. ``check`` says whether it can be reached and read. ``describe``
returns a ``DescribeCard``: what the source holds, in named fields only, with no cell value.
``fetch`` stores the data and writes a ``SnapshotManifest`` beside it, so what was stored can be
traced to where it came from and compared with what the source published.

Searching is deliberately not a verb here. Only a repository can be searched, and a search
returns candidates to rank rather than a source to read.
"""

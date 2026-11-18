"""The outcome bench: real runs on a family of generated tables with a known answer, scored on the
science of the locked plan and, for a chosen subset, of the result.

``world`` makes the tables and their truth, ``researcher`` answers the questions of a run from a
knowledge model, ``drive`` runs one table through the Platform, ``score`` reads the saved objects
against the truth and ``report`` writes the rates across the family.
"""

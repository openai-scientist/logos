"""The data Workspace's phases as the platform's phase service runs them: the data core's
readings on the shared engine (``logos_dataset.phases``)."""

from logos_data.record import MemoryRecord
from logos_dataset import handoff, phases


def progress(cleaning, published=False, critique=None, *, chosen=False):
    rows = phases.rows(handoff.readings(cleaning, published, critique, chosen=chosen))
    record = cleaning.record if cleaning is not None else MemoryRecord()
    return phases.PLAN.progress(rows, phases.PLAN.current(record))

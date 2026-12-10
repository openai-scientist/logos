"""The data Workspace's phases as the platform's phase service runs them: the data core's
readings on the shared engine (``logos_dataset.phases``)."""

from logos_data.record import MemoryRecord
from logos_dataset import handoff, phases


def progress(cleaning, published=False, critique=None, *, chosen=False):
    rows = phases.rows(handoff.readings(cleaning, published, critique, chosen=chosen))
    record = cleaning.record if cleaning is not None else MemoryRecord()
    return phases.PLAN.progress(rows, phases.PLAN.current(record))


def change(cleaning, to, published=False, critique=None):
    return phases.PLAN.change(progress(cleaning, published, critique), to)


def move(cleaning, to, *, by, summary, reason=None, published=False, critique=None):
    """A move and the limitations it carries, as the platform makes it."""
    done, entered = phases.PLAN.move(
        cleaning.record, progress(cleaning, published, critique), to, by=by, summary=summary,
        reason=reason,
    )  # fmt: skip
    return done, entered, phases.carry(cleaning, done, entered)

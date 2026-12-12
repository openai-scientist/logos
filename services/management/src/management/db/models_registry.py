"""Imports every model module so the metadata is complete for Alembic."""

import management.audit.models  # noqa: F401
import management.authority.models  # noqa: F401
import management.configuration.models  # noqa: F401
import management.connections.models  # noqa: F401
import management.datasets.models  # noqa: F401
import management.db.outbox  # noqa: F401
import management.explore.models  # noqa: F401
import management.identity.models  # noqa: F401
import management.monitoring.models  # noqa: F401
import management.papers.models  # noqa: F401
import management.projects.models  # noqa: F401
import management.research.jobs.models  # noqa: F401
import management.research.models  # noqa: F401
import management.research.release.models  # noqa: F401
import management.runners.models  # noqa: F401
import management.skills.models  # noqa: F401
import management.workspace.models  # noqa: F401

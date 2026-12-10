"""Store paper indexing jobs and chunks in an isolated PostgreSQL schema.

Revision ID: 20261211_0130
Revises: 20261210_0129
"""

from alembic import op

revision = "20261211_0130"
down_revision = "20261210_0129"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE SCHEMA IF NOT EXISTS papers")
    op.execute("""
        CREATE TABLE papers.jobs (
          file_id uuid PRIMARY KEY REFERENCES project_files(id) ON DELETE CASCADE,
          project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
          sha256 varchar(64) NOT NULL,
          pipeline_version text NOT NULL, filename text NOT NULL, content bytea,
          status text NOT NULL, attempts integer NOT NULL DEFAULT 0,
          next_run_at timestamptz NOT NULL DEFAULT now(), last_error text,
          generation uuid NOT NULL, updated_at timestamptz NOT NULL DEFAULT now(),
          chunk_count integer NOT NULL DEFAULT 0
        )
    """)
    op.execute("CREATE INDEX papers_jobs_queue ON papers.jobs (status, next_run_at)")
    op.execute("""
        CREATE TABLE papers.chunks (
          id text PRIMARY KEY, project_id uuid NOT NULL,
          file_id uuid NOT NULL REFERENCES papers.jobs(file_id) ON DELETE CASCADE,
          sha256 varchar(64) NOT NULL, pipeline_version text NOT NULL,
          content text NOT NULL, metadata jsonb NOT NULL, embedding vector(384) NOT NULL,
          search tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
        )
    """)
    op.execute("CREATE INDEX papers_chunks_search ON papers.chunks USING gin (search)")
    op.execute("CREATE INDEX papers_chunks_project_file ON papers.chunks (project_id, file_id)")


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TABLE papers.chunks")
        op.execute("DROP TABLE papers.jobs")
        op.execute("DROP SCHEMA papers")

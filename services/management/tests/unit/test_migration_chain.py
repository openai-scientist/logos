from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory


def test_migrations_have_one_head():
    root = Path(__file__).parents[2]
    config = Config(str(root / "alembic.ini"))
    script = ScriptDirectory.from_config(config)

    assert script.get_heads() == ["20261120_0075"]

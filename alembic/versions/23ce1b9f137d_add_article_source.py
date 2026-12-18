"""Record the scraper that collected an article, leaving legacy rows nullable."""

from alembic import op
import sqlalchemy as sa


revision = "23ce1b9f137d"
down_revision = "ebe0cc43e1b4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("articles", sa.Column("source", sa.String(length=100), nullable=True))
    op.create_index("ix_articles_source", "articles", ["source"])


def downgrade() -> None:
    op.drop_index("ix_articles_source", table_name="articles")
    op.drop_column("articles", "source")

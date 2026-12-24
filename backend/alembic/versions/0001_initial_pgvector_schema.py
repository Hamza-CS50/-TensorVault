"""Initial PostgreSQL + pgvector HNSW schema migration."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision = "0001_initial_pgvector_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "model_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("task", sa.String(length=32), nullable=False),
        sa.Column("checkpoint", sa.String(length=256), nullable=False),
        sa.Column("embedding_dims", sa.Integer(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_model_versions_name_task", "model_versions", ["name", "task"], unique=True)

    op.create_table(
        "inference_records",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("image_hash", sa.String(length=64), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("mime_type", sa.String(length=64), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("top_label", sa.String(length=128), nullable=False),
        sa.Column("top_confidence", sa.Float(), nullable=False),
        sa.Column("predictions", postgresql.JSONB(), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_inference_records_hash_model", "inference_records", ["image_hash", "model_name"])
    op.create_index("ix_inference_records_top_label", "inference_records", ["top_label"])
    op.create_index("ix_inference_records_created_at", "inference_records", ["created_at"])

    op.create_table(
        "image_embeddings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "inference_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("inference_records.id", ondelete="CASCADE"),
            nullable=True,
            unique=True,
        ),
        sa.Column("image_hash", sa.String(length=64), nullable=False),
        sa.Column("label", sa.String(length=128), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False, server_default=sa.text("512")),
        sa.Column("vector", Vector(512), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_image_embeddings_hash_model",
        "image_embeddings",
        ["image_hash", "model_name"],
        unique=True,
    )
    op.execute(
        """
        CREATE INDEX ix_image_embeddings_vector_hnsw
        ON image_embeddings
        USING hnsw (vector vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """
    )


def downgrade() -> None:
    op.drop_table("image_embeddings")
    op.drop_table("inference_records")
    op.drop_table("model_versions")

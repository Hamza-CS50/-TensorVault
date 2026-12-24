"""SQLAlchemy 2.0 ORM models with PostgreSQL pgvector HNSW indexing."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class ModelVersion(Base):
    """Registry entry tracking pretrained checkpoint versions."""

    __tablename__ = "model_versions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)  # classify | embed
    checkpoint: Mapped[str] = mapped_column(String(256), nullable=False)
    embedding_dims: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_model_versions_name_task", "name", "task", unique=True),
    )


class InferenceRecord(Base):
    """Persisted classification result linked to its content-addressed SHA-256 digest."""

    __tablename__ = "inference_records"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    image_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False, default="upload")
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    top_label: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    top_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    predictions: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    embedding: Mapped[ImageEmbedding | None] = relationship(
        back_populates="inference",
        uselist=False,
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_inference_records_hash_model", "image_hash", "model_name"),
    )


class ImageEmbedding(Base):
    """L2-normalized 512-dim vector embedding indexed with pgvector HNSW cosine ops."""

    __tablename__ = "image_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    inference_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("inference_records.id", ondelete="CASCADE"),
        nullable=True,
        unique=True,
    )
    image_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False, default=512)
    vector: Mapped[list[float]] = mapped_column(Vector(512), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    inference: Mapped[InferenceRecord | None] = relationship(back_populates="embedding")

    __table_args__ = (
        Index(
            "ix_image_embeddings_vector_hnsw",
            "vector",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"vector": "vector_cosine_ops"},
        ),
        Index("ix_image_embeddings_hash_model", "image_hash", "model_name", unique=True),
    )

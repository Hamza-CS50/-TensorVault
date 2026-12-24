"""Async repository pattern encapsulating SQLAlchemy 2.0 & pgvector HNSW queries."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ImageEmbedding, InferenceRecord


class InferenceRepository:
    """Typed PostgreSQL + pgvector data access layer."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_inference(
        self,
        *,
        image_hash: str,
        filename: str,
        mime_type: str,
        width: int,
        height: int,
        model_name: str,
        top_label: str,
        top_confidence: float,
        predictions: list[dict[str, Any]],
        cache_hit: bool,
        latency_ms: float,
    ) -> InferenceRecord:
        record = InferenceRecord(
            image_hash=image_hash,
            filename=filename,
            mime_type=mime_type,
            width=width,
            height=height,
            model_name=model_name,
            top_label=top_label,
            top_confidence=top_confidence,
            predictions=predictions,
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )
        self._session.add(record)
        await self._session.flush()
        return record

    async def list_inferences(
        self, *, limit: int = 50, offset: int = 0
    ) -> list[InferenceRecord]:
        stmt = (
            select(InferenceRecord)
            .order_by(InferenceRecord.created_at.desc())
            .offset(offset)
            .limit(min(limit, 200))
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_inference(self, record_id: uuid.UUID) -> InferenceRecord | None:
        return await self._session.get(InferenceRecord, record_id)

    async def upsert_embedding(
        self,
        *,
        image_hash: str,
        label: str,
        model_name: str,
        dimensions: int,
        vector: list[float],
        inference_id: uuid.UUID | None = None,
        notes: str | None = None,
    ) -> ImageEmbedding:
        stmt = (
            pg_insert(ImageEmbedding)
            .values(
                image_hash=image_hash,
                label=label,
                model_name=model_name,
                dimensions=dimensions,
                vector=vector,
                inference_id=inference_id,
                notes=notes,
            )
            .on_conflict_do_update(
                index_elements=["image_hash", "model_name"],
                set_={"label": label, "vector": vector},
            )
            .returning(ImageEmbedding)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one()

    async def search_similar_vectors(
        self,
        *,
        query_vector: list[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[tuple[ImageEmbedding, float]]:
        """Execute HNSW-indexed cosine distance search via pgvector `<=>` operator."""
        distance_col = ImageEmbedding.vector.cosine_distance(query_vector).label("cosine_distance")
        max_distance = 1.0 - min_similarity

        stmt = (
            select(ImageEmbedding, distance_col)
            .where(distance_col <= max_distance)
            .order_by(distance_col.asc())
            .limit(min(top_k, 50))
        )
        result = await self._session.execute(stmt)
        return [(row[0], float(row[1])) for row in result.all()]

"""Application service orchestrating Redis singleflight cache, ML inference, and Postgres."""

from __future__ import annotations

import time
import uuid
from typing import Any

from app.cache.redis_client import RedisCache
from app.core.config import Settings
from app.core.exceptions import InvalidMediaError, ResourceNotFoundError
from app.core.security import decode_and_validate_image
from app.ml.base import VisionModelProtocol
from app.repositories.inference_repo import InferenceRepository
from app.schemas.inference import (
    ClassifyResponse,
    EmbedResponse,
    InferenceRecordDTO,
    PredictionItem,
    SimilarityMatch,
    SimilaritySearchRequest,
    SimilaritySearchResponse,
)


class InferenceService:
    """Use-case layer decoupling FastAPI transport from ML, cache, and database details."""

    def __init__(
        self,
        *,
        settings: Settings,
        cache: RedisCache,
        ml_service: VisionModelProtocol,
        repo: InferenceRepository,
    ) -> None:
        self._settings = settings
        self._cache = cache
        self._ml = ml_service
        self._repo = repo

    async def classify_image(
        self,
        *,
        data: bytes,
        filename: str,
        mime_type: str,
        top_k: int = 5,
    ) -> ClassifyResponse:
        started = time.perf_counter()
        image, digest = decode_and_validate_image(data, self._settings.max_upload_bytes)
        cache_key = self._cache.build_key("classify", self._settings.classifier_model_name, digest)

        async def compute() -> dict[str, Any]:
            result = await self._ml.classify(image, top_k=top_k)
            return {
                "model_name": result.model_name,
                "width": result.width,
                "height": result.height,
                "predictions": [
                    {"label": p.label, "confidence": p.confidence} for p in result.predictions
                ],
            }

        payload, cache_hit = await self._cache.get_or_compute(cache_key, compute)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        preds = payload["predictions"]

        record = await self._repo.create_inference(
            image_hash=digest,
            filename=filename[:255],
            mime_type=mime_type[:64],
            width=int(payload["width"]),
            height=int(payload["height"]),
            model_name=str(payload["model_name"]),
            top_label=str(preds[0]["label"]),
            top_confidence=float(preds[0]["confidence"]),
            predictions=preds,
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )

        return ClassifyResponse(
            record_id=record.id,
            image_hash=digest,
            model_name=record.model_name,
            width=record.width,
            height=record.height,
            top_label=record.top_label,
            top_confidence=record.top_confidence,
            predictions=[PredictionItem(**p) for p in preds],
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )

    async def embed_image(
        self,
        *,
        data: bytes,
        label: str = "unlabeled",
    ) -> EmbedResponse:
        started = time.perf_counter()
        image, digest = decode_and_validate_image(data, self._settings.max_upload_bytes)
        model_id = f"{self._settings.embedding_model_name}_{self._settings.embedding_pretrained}"
        cache_key = self._cache.build_key("embed", model_id, digest)

        async def compute() -> dict[str, Any]:
            result = await self._ml.embed_image(image)
            return {
                "model_name": result.model_name,
                "dimensions": result.dimensions,
                "norm": result.norm,
                "vector": list(result.vector),
            }

        payload, cache_hit = await self._cache.get_or_compute(cache_key, compute)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        row = await self._repo.upsert_embedding(
            image_hash=digest,
            label=label[:128],
            model_name=str(payload["model_name"]),
            dimensions=int(payload["dimensions"]),
            vector=list(payload["vector"]),
        )

        return EmbedResponse(
            embedding_id=row.id,
            image_hash=digest,
            model_name=row.model_name,
            dimensions=row.dimensions,
            norm=float(payload["norm"]),
            vector=list(payload["vector"]),
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )

    async def search_similar(self, req: SimilaritySearchRequest) -> SimilaritySearchResponse:
        started = time.perf_counter()
        if req.query_text:
            query_mode = "text"
            emb = await self._ml.embed_text(req.query_text)
            query_vector = list(emb.vector)
        elif req.query_vector:
            query_mode = "vector"
            query_vector = req.query_vector
        else:
            raise InvalidMediaError("Provide either query_text or query_vector.")

        rows = await self._repo.search_similar_vectors(
            query_vector=query_vector,
            top_k=req.top_k,
            min_similarity=req.min_similarity,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        matches = [
            SimilarityMatch(
                embedding_id=emb_row.id,
                image_hash=emb_row.image_hash,
                label=emb_row.label,
                model_name=emb_row.model_name,
                cosine_similarity=round(1.0 - dist, 6),
                cosine_distance=round(dist, 6),
            )
            for emb_row, dist in rows
        ]
        return SimilaritySearchResponse(
            query_mode=query_mode,
            matches=matches,
            latency_ms=latency_ms,
        )

    async def list_records(self, *, limit: int = 50, offset: int = 0) -> list[InferenceRecordDTO]:
        rows = await self._repo.list_inferences(limit=limit, offset=offset)
        return [InferenceRecordDTO.model_validate(row) for row in rows]

    async def get_record(self, record_id: uuid.UUID) -> InferenceRecordDTO:
        row = await self._repo.get_inference(record_id)
        if row is None:
            raise ResourceNotFoundError(f"Inference record {record_id} was not found.")
        return InferenceRecordDTO.model_validate(row)

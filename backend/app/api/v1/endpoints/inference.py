"""Async FastAPI inference endpoints for classification, embeddings, search, and caching."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from app.api.deps import CacheDep, InferenceServiceDep, enforce_auth_and_rate_limit
from app.schemas.inference import (
    CacheStatsResponse,
    ClassifyResponse,
    EmbedResponse,
    InferenceRecordDTO,
    SimilaritySearchRequest,
    SimilaritySearchResponse,
)

router = APIRouter(
    tags=["Inference"],
    dependencies=[Depends(enforce_auth_and_rate_limit)],
)


@router.post(
    "/classify",
    response_model=ClassifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify an image using pretrained ConvNeXt with Redis singleflight caching",
)
async def classify_image(
    response: Response,
    service: InferenceServiceDep,
    file: Annotated[UploadFile, File(description="JPEG, PNG, or WebP image")],
    top_k: Annotated[int, Query(ge=1, le=5)] = 5,
) -> ClassifyResponse:
    data = await file.read()
    result = await service.classify_image(
        data=data,
        filename=file.filename or "upload",
        mime_type=file.content_type or "image/jpeg",
        top_k=top_k,
    )
    response.headers["X-Cache"] = "HIT" if result.cache_hit else "MISS"
    response.headers["X-Image-Hash"] = result.image_hash
    return result


@router.post(
    "/embed",
    response_model=EmbedResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate an L2-normalized OpenCLIP vector embedding and upsert into pgvector",
)
async def embed_image(
    response: Response,
    service: InferenceServiceDep,
    file: Annotated[UploadFile, File(description="JPEG, PNG, or WebP image")],
    label: Annotated[str, Query(min_length=1, max_length=128)] = "unlabeled",
) -> EmbedResponse:
    data = await file.read()
    result = await service.embed_image(data=data, label=label)
    response.headers["X-Cache"] = "HIT" if result.cache_hit else "MISS"
    response.headers["X-Image-Hash"] = result.image_hash
    return result


@router.post(
    "/search/similar",
    response_model=SimilaritySearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Run pgvector HNSW cosine similarity search by text prompt or raw vector",
)
async def search_similar(
    payload: SimilaritySearchRequest,
    service: InferenceServiceDep,
) -> SimilaritySearchResponse:
    return await service.search_similar(payload)


@router.get("/records", response_model=list[InferenceRecordDTO])
async def list_records(
    service: InferenceServiceDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[InferenceRecordDTO]:
    return await service.list_records(limit=limit, offset=offset)


@router.get("/records/{record_id}", response_model=InferenceRecordDTO)
async def get_record(
    record_id: uuid.UUID,
    service: InferenceServiceDep,
) -> InferenceRecordDTO:
    return await service.get_record(record_id)


@router.get("/cache/stats", response_model=CacheStatsResponse)
async def get_cache_stats(cache: CacheDep) -> CacheStatsResponse:
    return CacheStatsResponse(**(await cache.stats()))


@router.post("/cache/invalidate")
async def invalidate_cache(
    cache: CacheDep,
    namespace: Annotated[str | None, Query(pattern="^(classify|embed)$")] = None,
) -> dict[str, int | str]:
    prefix = f"tv:v1:{namespace}:*" if namespace else "tv:v1:*"
    deleted = await cache.flush_namespace(prefix)
    return {"prefix": prefix, "deleted": deleted}

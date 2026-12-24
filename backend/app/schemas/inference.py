"""Strict Pydantic v2 request and response DTOs."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PredictionItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str = Field(..., min_length=1, max_length=128)
    confidence: float = Field(..., ge=0.0, le=1.0)


class ClassifyResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_id: uuid.UUID
    image_hash: str = Field(..., min_length=64, max_length=64)
    model_name: str
    width: int
    height: int
    top_label: str
    top_confidence: float
    predictions: list[PredictionItem]
    cache_hit: bool
    latency_ms: float


class EmbedResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    embedding_id: uuid.UUID
    image_hash: str = Field(..., min_length=64, max_length=64)
    model_name: str
    dimensions: int
    norm: float
    vector: list[float]
    cache_hit: bool
    latency_ms: float


class SimilaritySearchRequest(BaseModel):
    query_text: str | None = Field(default=None, min_length=1, max_length=500)
    query_vector: list[float] | None = Field(default=None, min_length=64, max_length=4096)
    top_k: int = Field(default=5, ge=1, le=50)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)


class SimilarityMatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    embedding_id: uuid.UUID
    image_hash: str
    label: str
    model_name: str
    cosine_similarity: float
    cosine_distance: float


class SimilaritySearchResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_mode: str
    matches: list[SimilarityMatch]
    latency_ms: float


class InferenceRecordDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    image_hash: str
    filename: str
    mime_type: str
    model_name: str
    top_label: str
    top_confidence: float
    predictions: list[PredictionItem]
    cache_hit: bool
    latency_ms: float
    created_at: datetime


class CacheStatsResponse(BaseModel):
    hits: int
    misses: int
    coalesced: int
    errors: int
    hit_rate: float
    key_count: int
    memory_bytes: int
    ttl_seconds: int


class HealthResponse(BaseModel):
    status: str
    database: bool
    redis: bool
    ml_model: bool
    device: str

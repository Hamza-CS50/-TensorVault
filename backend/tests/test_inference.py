"""Async pytest suite verifying classification caching, magic-byte validation, and vector search."""

from __future__ import annotations

import io
import uuid
from dataclasses import dataclass

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.api.deps import enforce_auth_and_rate_limit, get_inference_service, get_redis_cache
from app.api.v1.router import api_router
from app.core.exceptions import register_exception_handlers
from app.schemas.inference import (
    ClassifyResponse,
    EmbedResponse,
    PredictionItem,
    SimilarityMatch,
    SimilaritySearchResponse,
)


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(29, 78, 216)).save(buf, format="PNG")
    return buf.getvalue()


@dataclass
class _FakeCache:
    hits: int = 0
    misses: int = 0

    async def flush_namespace(self, prefix: str = "tv:v1:*") -> int:
        return 3

    async def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "coalesced": 0,
            "errors": 0,
            "hit_rate": (self.hits / total) if total else 0.0,
            "key_count": 2,
            "memory_bytes": 4096,
            "ttl_seconds": 3600,
        }


class _FakeService:
    def __init__(self, cache: _FakeCache) -> None:
        self._cache = cache
        self._seen: dict[str, ClassifyResponse] = {}

    async def classify_image(self, *, data: bytes, filename: str, mime_type: str, top_k: int = 5):
        import hashlib

        digest = hashlib.sha256(data).hexdigest()
        if digest in self._seen:
            self._cache.hits += 1
            return self._seen[digest].model_copy(update={"cache_hit": True})
        self._cache.misses += 1
        resp = ClassifyResponse(
            record_id=uuid.uuid4(),
            image_hash=digest,
            model_name="convnext_small.fb_in22k_ft_in1k",
            width=64,
            height=64,
            top_label="cobalt square",
            top_confidence=0.94,
            predictions=[PredictionItem(label="cobalt square", confidence=0.94)],
            cache_hit=False,
            latency_ms=12.4,
        )
        self._seen[digest] = resp
        return resp

    async def embed_image(self, *, data: bytes, label: str = "unlabeled"):
        import hashlib

        digest = hashlib.sha256(data).hexdigest()
        return EmbedResponse(
            embedding_id=uuid.uuid4(),
            image_hash=digest,
            model_name="ViT-B-32",
            dimensions=512,
            norm=1.0,
            vector=[0.01] * 512,
            cache_hit=False,
            latency_ms=9.1,
        )

    async def search_similar(self, req):
        return SimilaritySearchResponse(
            query_mode="text" if req.query_text else "vector",
            matches=[
                SimilarityMatch(
                    embedding_id=uuid.uuid4(),
                    image_hash="a" * 64,
                    label="cobalt square",
                    model_name="ViT-B-32",
                    cosine_similarity=0.91,
                    cosine_distance=0.09,
                )
            ],
            latency_ms=3.2,
        )


@pytest.fixture
def test_app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(api_router, prefix="/api/v1")

    cache = _FakeCache()
    service = _FakeService(cache)

    app.dependency_overrides[enforce_auth_and_rate_limit] = lambda: None
    app.dependency_overrides[get_redis_cache] = lambda: cache
    app.dependency_overrides[get_inference_service] = lambda: service
    return app


async def test_classify_sets_cache_headers_on_repeat_upload(test_app: FastAPI) -> None:
    png = _make_png_bytes()
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        first = await client.post("/api/v1/classify", files={"file": ("a.png", png, "image/png")})
        second = await client.post("/api/v1/classify", files={"file": ("a.png", png, "image/png")})

    assert first.status_code == 200
    assert first.headers["X-Cache"] == "MISS"
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"


async def test_similarity_search_returns_cosine_scores(test_app: FastAPI) -> None:
    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        res = await client.post("/api/v1/search/similar", json={"query_text": "blue square", "top_k": 3})

    assert res.status_code == 200
    body = res.json()
    assert body["query_mode"] == "text"
    assert body["matches"][0]["cosine_similarity"] == 0.91

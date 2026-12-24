# TensorVault FastAPI + PostgreSQL (pgvector) + Redis ML Backend

Production-grade asynchronous ML inference service implementing clean layered architecture, pretrained vision classification, OpenCLIP multimodal embeddings, PostgreSQL `pgvector` HNSW similarity search, and Redis singleflight caching.

## Architecture

- **API Layer** (`app/api/v1/`): Async FastAPI routers with `Annotated` dependency injection, RFC 9457 error responses, correlation IDs, Prometheus `/metrics`, and OpenTelemetry hooks.
- **Service Layer** (`app/services/`): Content-addressed SHA-256 cache-aside lookup with Redis distributed singleflight locking to eliminate cache stampedes.
- **ML Layer** (`app/ml/`): Swappable `Protocol` interfaces for `timm` ConvNeXt-Small classification and `open_clip` ViT-B/32 512-dim embeddings with `torch.inference_mode()`, AMP mixed precision, dynamic micro-batching (`asyncio.Queue`), and thread-pool offloading.
- **Persistence Layer** (`app/db/`, `app/repositories/`): SQLAlchemy 2.0 async ORM (`Mapped[]` / `mapped_column()`), `asyncpg` pool, Alembic migrations, and `pgvector` HNSW cosine distance indexing (`vector_cosine_ops`).
- **Cache Layer** (`app/cache/`): `redis.asyncio` pool with sliding-window rate limiting, TTL jitter, hit/miss counters, and graceful circuit-breaker fallback.

## Quickstart

```bash
cp .env.example .env
docker compose up --build
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

## Running Tests

```bash
uv pip install -e ".[dev]"
pytest -v
```

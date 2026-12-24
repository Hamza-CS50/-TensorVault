# TensorVault

**Full-Stack ML Inference Workbench & Production FastAPI + PostgreSQL (`pgvector`) + Redis Backend**

TensorVault combines an interactive web workbench for image classification, multimodal vector embeddings, semantic similarity search, and cache behavior analysis with a complete, modular Python 3.12 **FastAPI** backend built for high-throughput ML serving.

It is designed around clean layered architecture, modern async patterns, stampede-safe caching, and vector database indexing—ready to run locally via Docker Compose or explore live in the browser.

---

## Architecture Overview

```mermaid
flowchart LR
    Client["Web Workbench / API Client"] -->|REST / Multipart| API["FastAPI Async API\n(Pydantic v2 · RFC 9457)"]
    API -->|Sliding-Window Rate Limit\n& Singleflight Lock| Redis["Redis 7.4 Async Cache\n(SHA-256 Keyed · TTL Jitter)"]
    API -->|Dynamic Micro-Batching\nasyncio.Queue + AMP| ML["Pretrained ML Engine\n(ConvNeXt · OpenCLIP ViT-B/32)"]
    API -->|SQLAlchemy 2.0 Async\nasyncpg Pool| PG["PostgreSQL 17 + pgvector\n(HNSW Cosine Index)"]
    API --> Obs["Observability\n(structlog JSON · /metrics)"]
```

### Live Interactive Workbench (Port 3000)

- **Classify & Embed**: Upload JPEG/PNG/WebP images (or use built-in sample assets) to run classification with top-5 calibrated probabilities and generate L2-normalized multimodal embeddings with a dimension heatmap preview.
- **Vector Similarity Search**: Query indexed embeddings by natural language or image upload using exact cosine similarity and distance ranking.
- **Cache Lab**: Inspect live SHA-256 content-addressed cache entries, hit rates, TTL countdowns, and payload memory, or trigger a **5x concurrent singleflight test** proving only one model call executes under burst traffic.
- **Inference History**: Search and filter past inference runs by label, hash, or cache status, with optional Google Sign-In via Firebase Auth to persist records and vectors privately in Firestore.
- **FastAPI Backend Explorer**: Browse the full Python backend source tree directly inside the app with an architecture diagram, copy actions, and one-click ZIP download.

### Production Python Backend (`backend/`)

- **Async FastAPI Core**: Lifespan-managed resource initialization and graceful shutdown, `Annotated` dependency injection, correlation ID propagation (`ContextVar`), strict Pydantic v2 DTOs, and RFC 9457 (`application/problem+json`) exception handling.
- **Pretrained ML Engine**: Swappable `Protocol`-based vision service wrapping `timm` (`convnext_small.fb_in22k_ft_in1k`) for ImageNet classification and `open_clip` (`ViT-B-32` / `laion2b_s34b_b79k`) for 512-dim multimodal embeddings with `torch.inference_mode()`, AMP mixed precision, dynamic micro-batching (`asyncio.Queue`), and thread-pool offloading.
- **PostgreSQL 17 + `pgvector`**: SQLAlchemy 2.0 declarative async models (`Mapped[]` / `mapped_column()`), `asyncpg` connection pooling, Alembic migrations, and HNSW indexing (`vector_cosine_ops`, `m=16`, `ef_construction=64`) queried through the repository pattern.
- **Redis 7.4 Caching & Protection**: Async cache-aside lookup using SHA-256 content digests, atomic Lua-script distributed singleflight locks to eliminate cache stampedes, randomized TTL jitter, per-client sliding-window rate limiting, and graceful circuit-breaker degradation.
- **Observability & Packaging**: Machine-readable `structlog` JSON logs, Prometheus `/metrics` endpoint, Kubernetes-ready `/health/live` and `/health/ready` probes, multi-stage non-root `Dockerfile`, `docker-compose.yml`, and `pytest-asyncio` tests.

---

## Repository Structure

```text
.
├── backend/                              # Production FastAPI + pgvector + Redis backend
│   ├── app/
│   │   ├── api/
│   │   │   ├── deps.py                   # Annotated FastAPI dependencies (auth, DB, cache, ML)
│   │   │   └── v1/
│   │   │       ├── router.py             # Aggregated v1 router
│   │   │       └── endpoints/
│   │   │           ├── health.py         # /health/live & /health/ready probes
│   │   │           └── inference.py      # /classify, /embed, /search/similar, /records, /cache/*
│   │   ├── cache/
│   │   │   └── redis_client.py           # Async Redis cache, Lua singleflight lock & rate limiter
│   │   ├── core/
│   │   │   ├── config.py                 # Pydantic v2 BaseSettings configuration
│   │   │   ├── exceptions.py             # Typed domain errors -> RFC 9457 Problem Details
│   │   │   ├── logging.py                # structlog JSON logging + request_id contextvar
│   │   │   └── security.py               # Constant-time API key check & magic-byte validation
│   │   ├── db/
│   │   │   ├── models.py                 # SQLAlchemy 2.0 models + pgvector HNSW index
│   │   │   └── session.py                # asyncpg engine & session lifecycle manager
│   │   ├── ml/
│   │   │   ├── base.py                   # Protocol interfaces for swappable ML backends
│   │   │   └── model_service.py          # ConvNeXt + OpenCLIP dynamic micro-batching engine
│   │   ├── repositories/
│   │   │   └── inference_repo.py         # Async repository & pgvector cosine distance queries
│   │   ├── schemas/
│   │   │   └── inference.py              # Pydantic v2 request/response DTOs
│   │   ├── services/
│   │   │   └── inference_service.py      # Cache-aside + ML + DB orchestration
│   │   └── main.py                       # App factory, lifespan, CORS & Prometheus middleware
│   ├── alembic/
│   │   └── versions/
│   │       └── 0001_initial_pgvector_schema.py
│   ├── alembic.ini
│   ├── docker-compose.yml                # Postgres 17 (pgvector) + Redis 7.4 + FastAPI API
│   ├── Dockerfile                        # Multi-stage non-root image with uv
│   ├── pyproject.toml                    # Dependencies, Ruff, Mypy strict & Pytest config
│   ├── .env.example
│   └── tests/
│       └── test_inference.py             # Async httpx tests for caching & vector search
├── server/
│   ├── cache.ts                          # In-memory SHA-256 LRU/TTL singleflight cache
│   └── gemini.ts                         # Server-side classification & embedding helpers
├── server.ts                             # Express + Vite full-stack server (port 3000)
├── src/
│   ├── components/                       # Workbench, Vector Search, History, Cache Lab, Explorer
│   ├── lib/                              # API client, Firebase sync, shared TypeScript types
│   ├── App.tsx
│   └── index.css
├── firebase-blueprint.json               # Firestore schema blueprint
├── firestore.rules                       # Owner-isolated, hardened Firestore security rules
├── security_spec.md                      # Payload-first security invariants & test scenarios
├── .env.example
└── package.json
```

---

## Quick Start

### 1. Run the FastAPI + PostgreSQL (`pgvector`) + Redis Stack

Requires Docker and Docker Compose.

```bash
cd backend
cp .env.example .env
# Update POSTGRES_PASSWORD and ALLOWED_API_KEYS in .env
docker compose up --build
```

- **API Base URL**: `http://localhost:8000/api/v1`
- **Health Readiness Probe**: `http://localhost:8000/api/v1/health/ready`
- **Prometheus Metrics**: `http://localhost:8000/metrics`
- **OpenAPI Docs** (non-production environments): `http://localhost:8000/docs`

### 2. Run the Interactive Web Workbench

Requires Node.js 20+ (or compatible runtime).

```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## API Reference (`/api/v1`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health/live` | Liveness probe confirming the API process is responsive. |
| `GET` | `/health/ready` | Readiness probe checking database, cache, and loaded model state. |
| `POST` | `/classify` | Classifies an image and returns top-5 labels, probabilities, SHA-256 hash, latency, and `X-Cache: HIT \| MISS`. |
| `POST` | `/embed` | Computes an L2-normalized embedding vector and upserts it for similarity search. |
| `POST` | `/search/similar` | Ranks stored embeddings by cosine similarity against a text query or image/vector input. |
| `GET` | `/records` | Lists persisted inference records with pagination. |
| `GET` | `/records/{record_id}` | Fetches a single inference record by UUID. |
| `GET` | `/cache/stats` | Returns cache hit/miss counts, coalesced requests, hit rate, key count, and memory usage. |
| `POST` | `/cache/invalidate` | Flushes the full cache or a specific namespace (`classify` or `embed`). |
| `GET` | `/backend/files` | *(Web Workbench)* Lists files in `backend/` for the in-app code explorer. |
| `GET` | `/backend/archive` | *(Web Workbench)* Downloads the complete `backend/` directory as a ZIP bundle. |

---

## Security & Reliability Practices

- **Strict Server-Side Secrets**: API keys and database credentials are read exclusively from server-side environment variables and never exposed to the browser.
- **Upload Hardening**: Incoming images are validated by magic bytes (JPEG, PNG, WebP), capped at 10 MB, and guarded against decompression bombs (`Image.MAX_IMAGE_PIXELS`).
- **API & Database Safety**: Constant-time API key comparison (`secrets.compare_digest`), parameterized SQLAlchemy 2.0 queries, and sliding-window Redis rate limiting.
- **Path Confinement**: The workbench backend explorer validates every resolved path against the `backend/` root directory to prevent path traversal.
- **User Data Isolation**: Firestore security rules enforce verified-email writes, strict key allowlists, immutable ownership and timestamps, bounded array sizes, and owner-only list queries.

---

## Verification & Testing

### Backend (Python)

```bash
cd backend
uv pip install -e ".[dev]"
pytest -v
ruff check app tests
mypy app
```

### Frontend & Server (TypeScript)

```bash
npm run lint
npm run build
```

---

## Environment Variables

See [`.env.example`](.env.example) for the web workbench and [`backend/.env.example`](backend/.env.example) for the FastAPI, PostgreSQL, Redis, and pretrained model settings. Never commit real credentials or `.env` files.

---

## License

Built as a modular reference architecture for production-ready ML inference systems. Adapt and deploy under your repository's chosen license.

"""Async Redis client with content-addressed caching, singleflight locks, and rate limiting."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import orjson
import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.core.logging import get_logger

T = TypeVar("T")
logger = get_logger(__name__)

# Atomic Lua script for releasing a distributed lock only if token matches
_RELEASE_LOCK_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
"""

# Atomic Lua script for sliding-window rate limiting
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call("ZREMRANGEBYSCORE", key, 0, now - window)
local count = redis.call("ZCARD", key)
if count >= limit then
    return 0
end
redis.call("ZADD", key, now, tostring(now) .. ":" .. tostring(math.random(1000000)))
redis.call("EXPIRE", key, math.ceil(window / 1000))
return 1
"""


class RedisCache:
    """High-throughput async Redis caching layer with stampede protection."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool = aioredis.ConnectionPool.from_url(
            str(settings.redis_url),
            max_connections=64,
            decode_responses=False,
            socket_timeout=2.0,
            socket_connect_timeout=2.0,
        )
        self._client = aioredis.Redis(connection_pool=self._pool)
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._errors = 0

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except RedisError:
            return False

    async def close(self) -> None:
        await self._client.aclose()
        await self._pool.disconnect()

    def build_key(self, namespace: str, model: str, image_hash: str) -> str:
        return f"tv:v1:{namespace}:{model}:{image_hash}"

    async def get_json(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._client.get(key)
            if raw is None:
                self._misses += 1
                return None
            self._hits += 1
            return orjson.loads(raw)
        except RedisError as exc:
            self._errors += 1
            logger.warning("redis_get_failed", key=key, error=str(exc))
            return None

    async def set_json(self, key: str, value: dict[str, Any], ttl: int | None = None) -> None:
        base_ttl = ttl or self._settings.redis_cache_ttl_seconds
        # Add +/- 10% jitter to prevent synchronized thundering-herd expiration
        jitter = int(base_ttl * random.uniform(-0.1, 0.1))
        final_ttl = max(10, base_ttl + jitter)
        try:
            await self._client.set(key, orjson.dumps(value), ex=final_ttl)
        except RedisError as exc:
            self._errors += 1
            logger.warning("redis_set_failed", key=key, error=str(exc))

    async def get_or_compute(
        self,
        key: str,
        factory: Callable[[], Awaitable[dict[str, Any]]],
        ttl: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Cache-aside lookup protected by a Redis singleflight distributed lock."""
        cached = await self.get_json(key)
        if cached is not None:
            return cached, True

        lock_key = f"lock:{key}"
        lock_token = f"{time.monotonic_ns()}-{random.randint(0, 999999)}"
        acquired = False

        try:
            acquired = bool(
                await self._client.set(
                    lock_key,
                    lock_token,
                    nx=True,
                    ex=self._settings.redis_lock_ttl_seconds,
                )
            )
        except RedisError as exc:
            self._errors += 1
            logger.warning("redis_lock_failed", key=lock_key, error=str(exc))

        if not acquired:
            # Wait briefly for leader request to populate the cache (singleflight)
            for _ in range(25):
                await asyncio.sleep(0.08)
                cached = await self.get_json(key)
                if cached is not None:
                    self._coalesced += 1
                    return cached, True

        try:
            # Double-check after acquiring lock
            if acquired:
                recheck = await self.get_json(key)
                if recheck is not None:
                    self._coalesced += 1
                    return recheck, True

            value = await factory()
            await self.set_json(key, value, ttl=ttl)
            return value, False
        finally:
            if acquired:
                try:
                    await self._client.eval(_RELEASE_LOCK_LUA, 1, lock_key, lock_token)
                except RedisError:
                    pass

    async def allow_request(self, client_id: str) -> bool:
        """Sliding-window per-client rate limiter backed by Redis sorted sets."""
        key = f"rl:{client_id}"
        now_ms = int(time.time() * 1000)
        window_ms = 60_000
        limit = self._settings.redis_rate_limit_per_minute
        try:
            allowed = await self._client.eval(_SLIDING_WINDOW_LUA, 1, key, now_ms, window_ms, limit)
            return bool(allowed)
        except RedisError as exc:
            logger.warning("redis_ratelimit_degraded", error=str(exc))
            return True

    async def flush_namespace(self, prefix: str = "tv:v1:*") -> int:
        deleted = 0
        try:
            async for key in self._client.scan_iter(match=prefix, count=250):
                await self._client.delete(key)
                deleted += 1
        except RedisError as exc:
            self._errors += 1
            logger.warning("redis_flush_failed", error=str(exc))
        return deleted

    async def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        memory_bytes = 0
        key_count = 0
        try:
            info = await self._client.info(section="memory")
            memory_bytes = int(info.get("used_memory", 0))
            key_count = int(await self._client.dbsize())
        except RedisError:
            pass
        return {
            "hits": self._hits,
            "misses": self._misses,
            "coalesced": self._coalesced,
            "errors": self._errors,
            "hit_rate": round(hit_rate, 4),
            "key_count": key_count,
            "memory_bytes": memory_bytes,
            "ttl_seconds": self._settings.redis_cache_ttl_seconds,
        }

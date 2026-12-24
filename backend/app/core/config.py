"""Strict Pydantic v2 application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime settings for the TensorVault ML API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    environment: Literal["development", "staging", "production", "test"] = "development"
    app_name: str = "TensorVault ML Backend"
    api_v1_prefix: str = "/api/v1"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    debug: bool = False

    # PostgreSQL + pgvector
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_user: str = "tensorvault"
    postgres_password: SecretStr = SecretStr("change_me_in_production")
    postgres_db: str = "tensorvault"
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=100)
    db_echo: bool = False

    # Redis Cache
    redis_url: RedisDsn = RedisDsn("redis://localhost:6379/0")
    redis_cache_ttl_seconds: int = Field(default=3600, ge=10, le=86400 * 30)
    redis_lock_ttl_seconds: int = Field(default=30, ge=5, le=300)
    redis_rate_limit_per_minute: int = Field(default=120, ge=10, le=10000)

    # Security & Uploads
    api_key_header: str = "X-API-Key"
    allowed_api_keys: str = ""
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)

    # Pretrained ML Models
    classifier_model_name: str = "convnext_small.fb_in22k_ft_in1k"
    embedding_model_name: str = "ViT-B-32"
    embedding_pretrained: str = "laion2b_s34b_b79k"
    embedding_dimensions: int = Field(default=512, ge=64, le=4096)
    ml_device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    ml_batch_max_size: int = Field(default=8, ge=1, le=64)
    ml_batch_wait_ms: int = Field(default=15, ge=1, le=250)
    ml_warmup_enabled: bool = True

    @computed_field
    @property
    def sqlalchemy_database_uri(self) -> str:
        dsn = PostgresDsn.build(
            scheme="postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            path=self.postgres_db,
        )
        return str(dsn)

    @property
    def api_keys_set(self) -> frozenset[str]:
        return frozenset(k.strip() for k in self.allowed_api_keys.split(",") if k.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return singleton validated settings instance."""
    return Settings()

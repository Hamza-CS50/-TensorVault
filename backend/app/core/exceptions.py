"""Typed domain exceptions mapped to RFC 9457 Problem Details responses."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.responses import ORJSONResponse


class AppError(Exception):
    """Base domain exception with structured HTTP problem metadata."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_type: str = "about:blank"
    title: str = "Internal Server Error"

    def __init__(self, detail: str, *, code: str | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code or self.__class__.__name__


class InvalidMediaError(AppError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    title = "Unsupported Media Type"


class PayloadTooLargeError(AppError):
    status_code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    title = "Payload Too Large"


class RateLimitExceededError(AppError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    title = "Rate Limit Exceeded"


class AuthenticationError(AppError):
    status_code = status.HTTP_401_UNAUTHORIZED
    title = "Unauthorized"


class ResourceNotFoundError(AppError):
    status_code = status.HTTP_404_NOT_FOUND
    title = "Not Found"


class InferenceUnavailableError(AppError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    title = "Inference Service Unavailable"


def register_exception_handlers(app: FastAPI) -> None:
    """Register global RFC 9457 JSON problem handlers."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> ORJSONResponse:
        return ORJSONResponse(
            status_code=exc.status_code,
            media_type="application/problem+json",
            content={
                "type": exc.error_type,
                "title": exc.title,
                "status": exc.status_code,
                "detail": exc.detail,
                "code": exc.code,
                "instance": str(request.url.path),
            },
        )

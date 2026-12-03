"""
Our own error classes and the one place that turns them into HTTP responses.

Service code just does:  raise NotFoundError("Document not found")
and the handler below sends:  404  {"detail": "Document not found"}
So routers don't need try/except everywhere, and every error has the same shape.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for all our errors. Each subclass sets its own status code."""

    status_code: int = 400

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class BadRequestError(AppError):
    # The request is understood but can't be processed (e.g. empty PDF)
    status_code = 400


class NotFoundError(AppError):
    status_code = 404


class PayloadTooLargeError(AppError):
    status_code = 413


class UnsupportedFileError(AppError):
    status_code = 415


class ExternalServiceError(AppError):
    # Gemini, Qdrant or Redis is down or returned an error.
    # 503 tells the client "try again later, it's not your fault".
    status_code = 503


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all error handlers to the app. Called once in main.py."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.warning("%s on %s %s: %s", type(exc).__name__, request.method, request.url.path, exc.message)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Any bug we didn't expect: log the full error for us,
        # but don't show internal details to the user.
        logger.exception("Unexpected error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Something went wrong. Please try again later."},
        )

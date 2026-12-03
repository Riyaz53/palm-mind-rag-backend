"""
Health check: is the API up, and can it reach the database?
"""

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.dependencies import DbSession

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check(db: DbSession) -> JSONResponse:
    checks: dict[str, str] = {}

    try:
        db.execute(text("SELECT 1"))  # simplest possible query
        checks["database"] = "ok"
    except Exception:
        logger.exception("Health check: database not reachable")
        checks["database"] = "unreachable"

    all_ok = all(value == "ok" for value in checks.values())
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={"status": "ok" if all_ok else "error", **checks},
    )

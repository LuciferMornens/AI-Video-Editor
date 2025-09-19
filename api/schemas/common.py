from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class StatusEnum(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class ErrorResponse(BaseModel):
    code: str = Field(..., description="Machine-readable error code.")
    message: str = Field(..., description="Human-readable error message.")
    details: Optional[Any] = Field(
        default=None,
        description="Optional structured details that help callers debug the failure.",
    )


class PaginationMeta(BaseModel):
    total: int = Field(..., ge=0)
    page: int = Field(..., ge=1)
    page_size: int = Field(..., ge=1)
    pages: int = Field(..., ge=0)
    has_next: bool
    has_prev: bool

    @classmethod
    def create(cls, *, total: int, page: int, page_size: int) -> "PaginationMeta":
        pages = (total + page_size - 1) // page_size if total > 0 else 0
        has_next = page < pages if pages else False
        has_prev = page > 1 and total > 0
        return cls(
            total=total,
            page=page,
            page_size=page_size,
            pages=pages,
            has_next=has_next,
            has_prev=has_prev,
        )


__all__ = ["StatusEnum", "ErrorResponse", "PaginationMeta"]

from __future__ import annotations

from typing import Any, Optional


class APIError(Exception):
    """Exception raised for API-friendly error responses."""

    def __init__(self, status_code: int, code: str, message: str, *, details: Optional[Any] = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


__all__ = ["APIError"]

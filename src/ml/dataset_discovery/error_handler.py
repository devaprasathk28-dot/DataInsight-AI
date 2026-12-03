"""
Phase 21: Error Handler.
Normalizes provider exceptions into ProviderError records while strictly redacting
sensitive credentials, API keys, and private tokens.
"""

import re
from typing import Optional
from src.ml.dataset_discovery.discovery_schema import ProviderError


class ErrorHandler:
    """Normalizes provider exceptions into secure, structured ProviderError objects."""

    SECRET_PATTERNS = [
        r"(Bearer\s+)[A-Za-z0-9_\-\.]{15,}",
        r"(key=)[A-Za-z0-9_\-\.]{15,}",
        r"(token=)[A-Za-z0-9_\-\.]{15,}",
        r"(password=)[^\s&]+",
        r"(secret=)[^\s&]+"
    ]

    @classmethod
    def sanitize_message(cls, message: str) -> str:
        """Redacts sensitive tokens and credentials from error messages."""
        sanitized = message
        for pattern in cls.SECRET_PATTERNS:
            sanitized = re.sub(pattern, r"\1[REDACTED]", sanitized, flags=re.IGNORECASE)
        return sanitized

    @classmethod
    def handle_exception(
        cls,
        provider_id: str,
        exc: Exception,
        query_id: Optional[str] = None
    ) -> ProviderError:
        raw_msg = str(exc)
        sanitized_msg = cls.sanitize_message(raw_msg)
        msg_lower = sanitized_msg.lower()

        error_type = "UNKNOWN_ERROR"
        status_code: Optional[int] = None
        retryable = False

        if "timeout" in msg_lower or "timed out" in msg_lower:
            error_type = "TIMEOUT"
            retryable = True
        elif "429" in msg_lower or "rate limit" in msg_lower:
            error_type = "RATE_LIMIT"
            status_code = 429
            retryable = True
        elif "401" in msg_lower or "403" in msg_lower or "auth_required" in msg_lower or "unauthorized" in msg_lower:
            error_type = "AUTH_REQUIRED"
            status_code = 401 if "401" in msg_lower else 403
            retryable = False
        elif "connection" in msg_lower or "network" in msg_lower or "reset" in msg_lower:
            error_type = "NETWORK_ERROR"
            retryable = True
        elif "not supported" in msg_lower:
            error_type = "NOT_SUPPORTED"
            retryable = False
        else:
            error_type = "SERVER_ERROR"
            retryable = False

        return ProviderError(
            provider=provider_id,
            error_type=error_type,
            status_code=status_code,
            message=sanitized_msg,
            retryable=retryable,
            query_id=query_id
        )

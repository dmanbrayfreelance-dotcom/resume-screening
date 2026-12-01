import hmac
from typing import Optional
from fastapi import Header, HTTPException, status
from backend.app.core.config import settings


async def require_admin_token(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """
    Protects write and DELETE routes when ADMIN_API_KEY is configured in .env.
    If ADMIN_API_KEY is empty, open local development mode is allowed.
    """
    expected = (settings.ADMIN_API_KEY or "").strip()
    if not expected:
        return

    provided = (x_api_key or "").strip()
    if not provided and authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Provide X-API-Key or Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

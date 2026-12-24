from fastapi import Header, HTTPException, status

from app.core.config import get_settings


async def require_internal_api_key(x_rag_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if not settings.rag_api_key:
        return
    if not x_rag_api_key or x_rag_api_key != settings.rag_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé interne RAG invalide.",
        )
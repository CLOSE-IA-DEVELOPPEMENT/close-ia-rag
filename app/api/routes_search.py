from fastapi import APIRouter, Depends

from app.core.security import require_internal_api_key
from app.models.schemas import SearchRequest, SearchResult
from app.pipeline.rerank import rerank
from app.pipeline.retrieval import search_chunks

router = APIRouter(dependencies=[Depends(require_internal_api_key)])


@router.post("/search", response_model=list[SearchResult])
async def search(payload: SearchRequest):
    candidates = search_chunks(
        query=payload.query,
        space_ids=payload.space_ids,
        source_ids=payload.source_ids,
        limit=min(payload.limit * 3, 30),
    )
    return rerank(payload.query, candidates, payload.limit)

from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends

from app.core.security import require_internal_api_key
from app.models.schemas import ChatRequest, ChatResponse, Citation
from app.pipeline.generate import generate_answer
from app.pipeline.rerank import rerank
from app.pipeline.retrieval import search_chunks

router = APIRouter(dependencies=[Depends(require_internal_api_key)])


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    candidates = search_chunks(
        query=payload.question,
        space_ids=payload.space_ids,
        source_ids=payload.source_ids,
        limit=12,
    )
    passages = rerank(payload.question, candidates, 5)
    has_evidence = bool(passages) and passages[0]["score"] >= 0.12
    evidence_passages = passages if has_evidence else []
    answer, model = generate_answer(payload.question, evidence_passages, payload.history)

    citations = [
        Citation(
            chunk_id=result["chunk_id"],
            source_id=result["source_id"],
            title=result["title"],
            page=result["page"],
            excerpt=result["text"][:500],
        )
        for result in passages
    ]
    insufficient = not evidence_passages
    return ChatResponse(
        answer=answer,
        citations=citations,
        insufficient_evidence=insufficient,
        model=model,
        retrieved_chunks=len(passages),
        conversation_id=payload.conversation_id or str(uuid4()),
        generated_at=datetime.now(timezone.utc),
    )

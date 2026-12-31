import json
import logging
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.security import require_internal_api_key
from app.models.schemas import ChatRequest, ChatResponse, Citation
from app.pipeline.generate import generate_answer, generate_answer_stream, stream_with_fallback
from app.pipeline.rerank import rerank
from app.pipeline.retrieval import search_chunks

router = APIRouter(dependencies=[Depends(require_internal_api_key)])
logger = logging.getLogger(__name__)


def _event(name: str, payload: object) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _citations(passages: list[dict]) -> list[Citation]:
    return [
        Citation(
            chunk_id=result["chunk_id"],
            source_id=result["source_id"],
            space_id=result["space_id"],
            version=result["version"],
            title=result["title"],
            page=result["page"],
            excerpt=result["text"][:500],
        )
        for result in passages
    ]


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
    answer, model = generate_answer(
        payload.question,
        evidence_passages,
        payload.history,
        payload.language_name,
    )

    citations = _citations(passages)
    insufficient = not evidence_passages
    return ChatResponse(
        answer=answer,
        citations=citations,
        insufficient_evidence=insufficient,
        model=model,
        retrieved_chunks=len(passages),
        conversation_id=payload.conversation_id or str(uuid4()),
        generated_at=datetime.now(timezone.utc),  # noqa: UP017 -- Python 3.10 compatibility
    )


@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest):
    candidates = search_chunks(
        query=payload.question,
        space_ids=payload.space_ids,
        source_ids=payload.source_ids,
        limit=12,
    )
    passages = rerank(payload.question, candidates, 5)
    has_evidence = bool(passages) and passages[0]["score"] >= 0.12
    evidence_passages = passages if has_evidence else []
    citations = _citations(evidence_passages)
    settings = get_settings()

    async def events():
        if not has_evidence:
            yield _event("insufficient", {})
            yield _event(
                "done",
                {"provider": "system", "model": "insufficient_evidence"},
            )
            return
        yield _event("references", [citation.model_dump() for citation in citations])
        provider = settings.llm_provider.lower()
        used_model = settings.llm_model if provider != "extractive" else "extractive"
        # Le choix de l'administrateur porte sur des modèles Google.
        chosen = payload.model if provider == "google" else None
        arguments = (
            payload.question,
            evidence_passages,
            payload.history,
            payload.language_name,
        )
        usage: dict[str, int] = {}
        try:
            if chosen and chosen != settings.llm_model:
                async for used_model, delta in stream_with_fallback(
                    chosen, *arguments, usage=usage
                ):
                    yield _event("text", {"delta": delta})
            else:
                async for delta in generate_answer_stream(*arguments, usage=usage):
                    yield _event("text", {"delta": delta})
        except Exception:
            logger.exception("Échec de génération de la réponse RAG.")
            yield _event(
                "error",
                {"code": "RAG_GENERATION_FAILED", "message": "La génération de la réponse a échoué."},
            )
            return
        yield _event(
            "done",
            {
                "provider": settings.llm_provider,
                "model": used_model,
                **usage,
            },
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )

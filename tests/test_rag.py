import asyncio
import os

os.environ["DATABASE_URL"] = "sqlite:///./test-rag.db"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["LLM_PROVIDER"] = "extractive"

from app.api import routes_chat
from app.models.schemas import ChatRequest
from app.pipeline.chunking import split_text
from app.pipeline.retrieval import (
    deactivate_source,
    initialize_database,
    replace_document,
    search_chunks,
)


def test_chunking_preserves_overlap():
    chunks = split_text("a" * 1000, chunk_size=600, overlap=100)
    assert len(chunks) == 2
    assert chunks[0][-100:] == chunks[1][:100]


def test_index_search_and_deactivate():
    initialize_database()
    replace_document(
        source_id="source-test",
        space_id="space-test",
        version=1,
        title="Procédure test",
        chunks=[{"text": "Le bouton d'arrêt est situé derrière la machine.", "page": 3}],
    )
    results = search_chunks(
        query="bouton arrêt machine",
        space_ids=["space-test"],
        source_ids=["source-test"],
        limit=5,
    )
    assert results
    assert results[0]["source_id"] == "source-test"
    assert results[0]["page"] == 3

    assert deactivate_source("source-test") == 1
    assert search_chunks("bouton arrêt", space_ids=["space-test"]) == []


def test_extractives_answer_streams_in_increments():
    from app.pipeline.generate import generate_answer_stream

    async def collect():
        return [
            chunk
            async for chunk in generate_answer_stream(
                "Question",
                [{"title": "Guide", "page": 1, "text": "Passage de référence."}],
                [],
            )
        ]

    chunks = asyncio.run(collect())
    assert len(chunks) > 1
    assert "".join(chunks).startswith("Réponse fondée sur les passages")


def test_chat_stream_emits_citations_text_and_done(monkeypatch):
    monkeypatch.setattr(
        routes_chat,
        "search_chunks",
        lambda **_: [
            {
                "chunk_id": 7,
                "source_id": "source-test",
                "space_id": "space-test",
                "version": 2,
                "title": "Guide",
                "page": 4,
                "text": "Passage utile",
                "score": 0.8,
            }
        ],
    )
    monkeypatch.setattr(routes_chat, "rerank", lambda *_: [
        {
            "chunk_id": 7,
            "source_id": "source-test",
            "space_id": "space-test",
            "version": 2,
            "title": "Guide",
            "page": 4,
            "text": "Passage utile",
            "score": 0.8,
        }
    ])

    async def answer_stream(*_):
        yield "Réponse"
        yield " partielle"

    monkeypatch.setattr(routes_chat, "generate_answer_stream", answer_stream)

    async def collect():
        response = await routes_chat.chat_stream(
            ChatRequest(question="Question", space_ids=["space-test"])
        )
        return "".join([chunk async for chunk in response.body_iterator])

    events = asyncio.run(collect())
    assert "event: references" in events
    assert '"source_id": "source-test"' in events
    assert 'event: text\ndata: {"delta": "Réponse"}' in events
    assert "event: done" in events
    assert '"provider": "extractive"' in events
    assert '"model": "extractive"' in events


def test_chat_stream_returns_insufficient_event_without_sources(monkeypatch):
    monkeypatch.setattr(routes_chat, "search_chunks", lambda **_: [])
    monkeypatch.setattr(routes_chat, "rerank", lambda *_: [])

    async def collect():
        response = await routes_chat.chat_stream(
            ChatRequest(question="Question", space_ids=["space-test"])
        )
        return "".join([chunk async for chunk in response.body_iterator])

    events = asyncio.run(collect())
    assert "event: insufficient" in events
    assert "event: done" in events
    assert "event: text" not in events

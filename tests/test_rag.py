import os
import tempfile

os.environ["DATABASE_URL"] = "sqlite:///./test-rag.db"
os.environ["EMBEDDING_PROVIDER"] = "local"

from app.core.config import get_settings
from app.pipeline.chunking import split_text
from app.pipeline.retrieval import initialize_database, replace_document, search_chunks, deactivate_source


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

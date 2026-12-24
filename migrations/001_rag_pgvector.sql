CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS rag_documents (
    id BIGSERIAL PRIMARY KEY,
    source_id TEXT NOT NULL,
    space_id TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    title TEXT,
    status TEXT NOT NULL DEFAULT 'AVAILABLE',
    deleted_at TIMESTAMPTZ,
    CONSTRAINT uq_rag_source_version UNIQUE (source_id, version)
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    page INTEGER,
    image_zone TEXT,
    embedding extensions.vector(768) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_space ON rag_documents(space_id);
CREATE INDEX IF NOT EXISTS idx_rag_source ON rag_documents(source_id);
CREATE INDEX IF NOT EXISTS idx_rag_chunk_document ON rag_chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_rag_embedding_hnsw
    ON rag_chunks USING hnsw (embedding extensions.vector_cosine_ops);

# CloseIA RAG

FastAPI service for PDF/image OCR, document chunking, vector indexing and cited answers.

## Database

Production uses the same Neon PostgreSQL database as the backend, with pgvector for embeddings.
Before starting the service for the first time, run `migrations/001_rag_pgvector.sql` against
that database (Neon SQL Editor or `psql`). The migration is safe to re-run. At startup, the RAG
service verifies that pgvector and its tables exist; it does not perform production migrations.

Set `DATABASE_URL` to the Neon PostgreSQL connection string, including `sslmode=require`.
Keep credentials in deployment secrets or a local ignored `.env`; never commit them.
SQLite is retained only for local tests and development.

The migration uses `extensions.vector(768)`, matching the schema used by the backend's
pgvector extension setup. The configured embedding provider must return 768 dimensions.
Google `gemini-embedding-2` and OpenAI `text-embedding-3-small` with `EMBEDDING_DIM=768` are
supported. Changing the embedding model/dimension for an existing index requires re-embedding
the corpus and a coordinated schema migration.

## Configuration

Copy `.env.example` to `.env` for local work, then configure the Neon URL, embedding provider/API
key, LLM provider/API key and `RAG_API_KEY`. In production, `RAG_API_KEY` is mandatory. The
backend must use the same key and `RAG_URL` must point to the RAG service's private address.

## API

- `GET /health`
- `POST /v1/rag/ingest` — multipart fields: `space_id`, `source_id`, `version`, `title`, `file`
- `DELETE /v1/rag/sources/{source_id}`
- `POST /v1/rag/search`
- `POST /v1/rag/chat`
- `POST /v1/rag/chat/stream` (SSE: `references`, `text`, `insufficient`, `done` or `error`; the final `done` event includes the provider and model used)

Ingestion, search and chat require `X-RAG-API-Key` when configured. Requests must supply at
least one authorized `space_id`; callers should derive that scope from the authenticated user,
not trust arbitrary client-provided IDs.

## Run and test

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
pytest
```

import json
import sqlite3
import threading
from contextlib import contextmanager

from app.core.config import get_settings
from app.pipeline.embeddings import cosine_similarity, embed_text

_lock = threading.RLock()


def database_path() -> str:
    url = get_settings().database_url
    if not url.startswith("sqlite:///"):
        raise RuntimeError("L'URL de base n'est pas SQLite.")
    return url.removeprefix("sqlite:///")


def is_postgres() -> bool:
    return get_settings().database_url.startswith(("postgresql://", "postgres://", "postgresql+psycopg://"))


def connect():
    url = get_settings().database_url
    if is_postgres():
        import psycopg
        from psycopg.rows import dict_row

        if url.startswith("postgresql+psycopg://"):
            url = url.replace("postgresql+psycopg://", "postgresql://", 1)
        return psycopg.connect(url, row_factory=dict_row)
    connection = sqlite3.connect(database_path(), check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def db_connection():
    connection = connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    if is_postgres():
        with db_connection() as connection:
            extension = connection.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            if not extension:
                raise RuntimeError(
                    "L'extension pgvector est absente. Activez-la puis exécutez "
                    "migrations/001_rag_pgvector.sql."
                )
            try:
                connection.execute("SELECT id FROM rag_documents LIMIT 0")
                connection.execute("SELECT embedding FROM rag_chunks LIMIT 0")
            except Exception as error:
                raise RuntimeError(
                    "Le schéma RAG PostgreSQL est absent ou incompatible. "
                    "Exécutez migrations/001_rag_pgvector.sql."
                ) from error
        return

    with _lock, db_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS rag_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                space_id TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                title TEXT,
                status TEXT NOT NULL DEFAULT 'AVAILABLE',
                deleted_at TEXT,
                UNIQUE(source_id, version)
            );
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                page INTEGER,
                image_zone TEXT,
                embedding TEXT NOT NULL,
                FOREIGN KEY(document_id) REFERENCES rag_documents(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_rag_space ON rag_documents(space_id);
            CREATE INDEX IF NOT EXISTS idx_rag_source ON rag_documents(source_id);
            CREATE INDEX IF NOT EXISTS idx_rag_chunk_document ON rag_chunks(document_id);
            """
        )


def deactivate_source(source_id: str) -> int:
    with _lock, db_connection() as connection:
        if is_postgres():
            cursor = connection.execute(
                "UPDATE rag_documents SET deleted_at = CURRENT_TIMESTAMP "
                "WHERE source_id = %s AND deleted_at IS NULL",
                (source_id,),
            )
        else:
            cursor = connection.execute(
                "UPDATE rag_documents SET deleted_at = CURRENT_TIMESTAMP WHERE source_id = ? AND deleted_at IS NULL",
                (source_id,),
            )
        return cursor.rowcount


def replace_document(
    source_id: str,
    space_id: str,
    version: int,
    title: str | None,
    chunks: list[dict],
) -> tuple[int, int]:
    with _lock, db_connection() as connection:
        if is_postgres():
            connection.execute(
                "DELETE FROM rag_documents WHERE source_id = %s AND version = %s",
                (source_id, version),
            )
            row = connection.execute(
                """
                INSERT INTO rag_documents(source_id, space_id, version, title, status, deleted_at)
                VALUES (%s, %s, %s, %s, 'AVAILABLE', NULL)
                RETURNING id
                """,
                (source_id, space_id, version, title),
            ).fetchone()
            document_id = int(row["id"])
            for chunk in chunks:
                embedding = embed_text(chunk["text"], title=title)
                connection.execute(
                    """
                    INSERT INTO rag_chunks(document_id, text, page, image_zone, embedding)
                    VALUES (%s, %s, %s, %s, %s::extensions.vector)
                    """,
                    (
                        document_id,
                        chunk["text"],
                        chunk.get("page"),
                        chunk.get("image_zone"),
                        _vector_literal(embedding),
                    ),
                )
            connection.execute(
                "UPDATE rag_documents SET deleted_at = CURRENT_TIMESTAMP "
                "WHERE source_id = %s AND version != %s",
                (source_id, version),
            )
            return document_id, len(chunks)

        connection.execute(
            "DELETE FROM rag_documents WHERE source_id = ? AND version = ?",
            (source_id, version),
        )
        cursor = connection.execute(
            """
            INSERT INTO rag_documents(source_id, space_id, version, title, status, deleted_at)
            VALUES (?, ?, ?, ?, 'AVAILABLE', NULL)
            """,
            (source_id, space_id, version, title),
        )
        document_id = int(cursor.lastrowid)
        for chunk in chunks:
            embedding = embed_text(chunk["text"], title=title)
            connection.execute(
                """
                INSERT INTO rag_chunks(document_id, text, page, image_zone, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    chunk["text"],
                    chunk.get("page"),
                    chunk.get("image_zone"),
                    json.dumps(embedding),
                ),
            )
        connection.execute(
            "UPDATE rag_documents SET deleted_at = CURRENT_TIMESTAMP "
            "WHERE source_id = ? AND version != ?",
            (source_id, version),
        )
        return document_id, len(chunks)


def search_chunks(
    query: str,
    space_ids: list[str] | None = None,
    source_ids: list[str] | None = None,
    limit: int = 5,
) -> list[dict]:
    query_embedding = embed_text(query, is_query=True)
    if is_postgres():
        clauses = ["d.deleted_at IS NULL", "d.status = 'AVAILABLE'"]
        filter_parameters: list[object] = []
        if space_ids:
            clauses.append("d.space_id = ANY(%s)")
            filter_parameters.append(space_ids)
        if source_ids:
            clauses.append("d.source_id = ANY(%s)")
            filter_parameters.append(source_ids)
        sql = f"""
            SELECT c.id AS chunk_id, c.text, c.page, c.image_zone,
                   d.source_id, d.space_id, d.version, d.title,
                   1 - (c.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS vector_score,
                   ts_rank(to_tsvector('simple', c.text), plainto_tsquery('simple', %s)) AS lexical_score
            FROM rag_chunks c
            JOIN rag_documents d ON d.id = c.document_id
            WHERE {" AND ".join(clauses)}
            ORDER BY (
                0.65 * (1 - (c.embedding OPERATOR(extensions.<=>) %s::extensions.vector)) +
                0.35 * ts_rank(to_tsvector('simple', c.text), plainto_tsquery('simple', %s))
            ) DESC
            LIMIT %s
        """
        with db_connection() as connection:
            results = connection.execute(
                sql,
                [
                    _vector_literal(query_embedding),
                    query,
                    *filter_parameters,
                    _vector_literal(query_embedding),
                    query,
                    limit,
                ],
            ).fetchall()
        return [
            {
                "chunk_id": row["chunk_id"],
                "source_id": row["source_id"],
                "space_id": row["space_id"],
                "version": row["version"],
                "title": row["title"],
                "page": row["page"],
                "text": row["text"],
                "score": round(max(float(row["vector_score"]) * 0.65 + float(row["lexical_score"]) * 0.35, 0.0), 6),
            }
            for row in results
        ]

    query_terms = set(query.lower().split())

    clauses = ["d.deleted_at IS NULL", "d.status = 'AVAILABLE'"]
    parameters: list[str] = []
    if space_ids:
        clauses.append("d.space_id IN (%s)" % ",".join("?" for _ in space_ids))
        parameters.extend(space_ids)
    if source_ids:
        clauses.append("d.source_id IN (%s)" % ",".join("?" for _ in source_ids))
        parameters.extend(source_ids)

    sql = """
        SELECT c.id AS chunk_id, c.text, c.page, c.image_zone, c.embedding,
               d.source_id, d.space_id, d.version, d.title
        FROM rag_chunks c
        JOIN rag_documents d ON d.id = c.document_id
        WHERE %s
    """ % " AND ".join(clauses)

    with _lock, connect() as connection:
        rows = connection.execute(sql, parameters).fetchall()

    results: list[dict] = []
    for row in rows:
        text = str(row["text"])
        terms = set(text.lower().split())
        exact_overlap = len(query_terms.intersection(terms)) / max(len(query_terms), 1)
        embedding = json.loads(str(row["embedding"]))
        vector_score = cosine_similarity(query_embedding, embedding)
        score = 0.65 * vector_score + 0.35 * exact_overlap
        results.append({
            "chunk_id": row["chunk_id"],
            "source_id": row["source_id"],
            "space_id": row["space_id"],
            "version": row["version"],
            "title": row["title"],
            "page": row["page"],
            "text": text,
            "score": round(max(score, 0.0), 6),
        })
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:limit]


def _vector_literal(values: list[float]) -> str:
    expected_dimension = get_settings().embedding_dim
    if len(values) != expected_dimension:
        raise ValueError(
            f"L'embedding généré a {len(values)} dimensions, mais pgvector est configuré pour "
            f"{expected_dimension}. Configurez EMBEDDING_DIM selon le modèle."
        )
    return "[" + ",".join(str(float(value)) for value in values) + "]"

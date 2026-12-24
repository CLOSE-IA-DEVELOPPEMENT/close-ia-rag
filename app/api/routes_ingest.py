from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.config import get_settings
from app.core.security import require_internal_api_key
from app.models.schemas import IngestResponse
from app.pipeline.chunking import split_text
from app.pipeline.ingest import extract_text
from app.pipeline.retrieval import deactivate_source, replace_document

router = APIRouter(dependencies=[Depends(require_internal_api_key)])

MAX_FILE_SIZE = 25 * 1024 * 1024
ALLOWED_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/heic",
    "image/heif",
    "image/webp",
}


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    space_id: str = Form(...),
    source_id: str = Form(...),
    version: int = Form(default=1, ge=1),
    title: str | None = Form(default=None),
    file: UploadFile = File(...),
):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Format non pris en charge. PDF, JPEG, PNG, HEIC ou WEBP attendu.",
        )

    file_bytes = await file.read(MAX_FILE_SIZE + 1)
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Le fichier dépasse la taille maximale de 25 Mo.",
        )

    try:
        pages, page_count = extract_text(file.filename or "document", file.content_type or "", file_bytes)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Impossible d'extraire le texte : {error}",
        )

    settings = get_settings()
    chunks: list[dict] = []
    for page_number, page_text in pages:
        for chunk_text in split_text(page_text, settings.chunk_size, settings.chunk_overlap):
            chunks.append({"text": chunk_text, "page": page_number})

    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Aucun texte exploitable n'a été extrait du document.",
        )

    _, chunk_count = replace_document(
        source_id=source_id,
        space_id=space_id,
        version=version,
        title=title,
        chunks=chunks,
    )
    text_chars = sum(len(chunk["text"]) for chunk in chunks)
    return IngestResponse(
        source_id=source_id,
        space_id=space_id,
        version=version,
        status="AVAILABLE",
        page_count=page_count,
        chunk_count=chunk_count,
        text_extracted_chars=text_chars,
        title=title,
    )


@router.delete("/sources/{source_id}")
async def deactivate_document(source_id: str):
    row_count = deactivate_source(source_id)
    return {"source_id": source_id, "deactivated": row_count > 0, "affected_documents": row_count}

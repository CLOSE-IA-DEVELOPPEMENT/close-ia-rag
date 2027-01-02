from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status

from app.core.security import require_internal_api_key
from app.pipeline.locate import locate_in_image, locate_in_pdf

router = APIRouter(dependencies=[Depends(require_internal_api_key)])

MAX_FILE_SIZE = 50 * 1024 * 1024


# Fonction « def » : rendu de page et OCR sont bloquants, FastAPI les exécute dans un fil séparé.
@router.post("/locate")
def locate(
    file: UploadFile = File(...),
    page: int = Form(default=1),
    excerpt: str = Form(default=""),
):
    data = file.file.read(MAX_FILE_SIZE + 1)
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Fichier trop lourd.")
    content_type = file.content_type or ""
    try:
        if content_type == "application/pdf" or (file.filename or "").lower().endswith(".pdf"):
            result = locate_in_pdf(data, page, excerpt[:2000])
        elif content_type.startswith("image/"):
            result = locate_in_image(data, excerpt[:2000])
        else:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "PDF ou image attendu.")
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Document illisible : {error}")
    return Response(
        content=result.png,
        media_type="image/png",
        headers={
            "X-Highlight-Count": str(result.count),
            "X-Page": str(result.page),
            "X-Page-Count": str(result.page_count),
            "X-Highlight-Y": str(result.focus_y),
        },
    )

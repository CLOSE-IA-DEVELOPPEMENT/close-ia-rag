from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.security import require_internal_api_key
from app.pipeline.scan import analyze_image

router = APIRouter(dependencies=[Depends(require_internal_api_key)])

MAX_IMAGE_SIZE = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


# Fonction « def » (et non async) : l'OCR est bloquant, FastAPI l'exécute dans un fil séparé.
@router.post("/ar/analyze")
def analyze(
    image: UploadFile = File(...),
    language: str = Form(default="fr"),
    question: str | None = Form(default=None),
):
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Format non pris en charge. JPEG, PNG ou WEBP attendu.")
    data = image.file.read(MAX_IMAGE_SIZE + 1)
    if len(data) > MAX_IMAGE_SIZE:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Image trop lourde (10 Mo maximum).")
    try:
        return analyze_image(data, language="en" if language == "en" else "fr", question=(question or "").strip() or None)
    except Exception as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Image illisible : {error}")

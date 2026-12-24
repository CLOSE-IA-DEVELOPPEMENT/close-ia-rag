import io
from pathlib import Path

import fitz
import pytesseract
from PIL import Image


def extract_pdf(file_bytes: bytes) -> tuple[list[tuple[int, str]], int]:
    document = fitz.open(stream=file_bytes, filetype="pdf")
    page_blocks: list[tuple[int, str]] = []
    try:
        for page_number, page in enumerate(document, start=1):
            text = (page.get_text("text") or "").strip()
            if len(text) < 40:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                text = pytesseract.image_to_string(image, lang="fra+eng")
            page_blocks.append((page_number, " ".join(text.split())))
    finally:
        document.close()
    return page_blocks, len(page_blocks)


def extract_image(file_bytes: bytes) -> tuple[list[tuple[int, str]], int]:
    image = Image.open(io.BytesIO(file_bytes))
    image.load()
    text = pytesseract.image_to_string(image, lang="fra+eng")
    return [(1, " ".join(text.split()))], 1


def extract_text(filename: str, content_type: str, file_bytes: bytes) -> tuple[list[tuple[int, str]], int]:
    suffix = Path(filename).suffix.lower()
    if content_type == "application/pdf" or suffix == ".pdf":
        return extract_pdf(file_bytes)
    if content_type.startswith("image/") or suffix in {".jpg", ".jpeg", ".png", ".heic", ".webp"}:
        return extract_image(file_bytes)
    raise ValueError("Format non pris en charge. PDF, JPEG, PNG, HEIC ou WEBP attendu.")
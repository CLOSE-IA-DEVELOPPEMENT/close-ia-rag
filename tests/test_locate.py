import io
import os

os.environ["DATABASE_URL"] = "sqlite:///./test-rag.db"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["LLM_PROVIDER"] = "extractive"

import fitz
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.pipeline.locate import _W, locate_in_pdf, match_words

TEXT_P1 = "Introduction generale du reglement interieur de l'etablissement."
TEXT_P2 = "Article 7. Toute absence doit etre justifiee par ecrit dans un delai de quarante huit heures."


def _pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), TEXT_P1, fontsize=12)
    page = doc.new_page()
    page.insert_text((72, 100), "Titre de la page deux", fontsize=16)
    page.insert_text((72, 200), TEXT_P2, fontsize=12)
    page.insert_text((72, 240), "Les retards sont notes par la vie scolaire.", fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_match_words_handles_gaps_and_case():
    words = [_W(t, i * 10, 0, i * 10 + 8, 10, (0, 0)) for i, t in enumerate("Toute absence doit etre JUSTIFIEE par ecrit".split())]
    found = match_words(words, "toute absence doit être justifiée par écrit")
    assert len(found) >= 5


def test_match_returns_nothing_for_unrelated_text():
    words = [_W(t, i * 10, 0, i * 10 + 8, 10, (0, 0)) for i, t in enumerate("alpha beta gamma delta epsilon".split())]
    assert match_words(words, "completely different sentence about nothing") == []


def test_locate_in_pdf_highlights_on_right_page():
    result = locate_in_pdf(_pdf(), 2, "Toute absence doit etre justifiee par ecrit dans un delai")
    assert result.page == 2 and result.page_count == 2
    assert result.count >= 1
    image = Image.open(io.BytesIO(result.png)).convert("RGB")
    # Des pixels jaunes/orange ont été dessinés.
    colored = sum(1 for r, g, b in image.getdata() if r > 200 and g > 150 and b < 120)
    assert colored > 200


def test_locate_unfound_excerpt_returns_page_without_highlight():
    result = locate_in_pdf(_pdf(), 1, "phrase totalement absente du document zebra licorne")
    assert result.count == 0 and len(result.png) > 1000


def test_endpoint_returns_png_with_headers():
    client = TestClient(app)
    response = client.post(
        "/v1/rag/locate",
        files={"file": ("a.pdf", _pdf(), "application/pdf")},
        data={"page": "2", "excerpt": "Article 7. Toute absence doit etre justifiee"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert int(response.headers["x-highlight-count"]) >= 1
    assert response.headers["x-page"] == "2"


def test_endpoint_rejects_other_types():
    client = TestClient(app)
    response = client.post("/v1/rag/locate", files={"file": ("a.txt", b"hello", "text/plain")}, data={"page": "1"})
    assert response.status_code == 415


def test_locate_in_scanned_pdf_uses_ocr():
    from PIL import ImageDraw, ImageFont
    from app.pipeline.locate import locate_in_image

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    if not os.path.exists(font_path):
        return
    image = Image.new("RGB", (1400, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 60), "Reglement interieur", fill="black", font=ImageFont.truetype(font_path, 48))
    draw.text((60, 200), "Toute absence doit etre justifiee par ecrit", fill="black", font=ImageFont.truetype(font_path, 44))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    result = locate_in_image(buffer.getvalue(), "Toute absence doit etre justifiee par ecrit")
    assert result.count >= 1
